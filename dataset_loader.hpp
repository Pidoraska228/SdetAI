#pragma once
// Подготовка обучающего текста из файла данных.
//
// Раньше train_main читал data.jsonl как ОБЫЧНЫЙ ТЕКСТ целиком: фигурные
// скобки, названия полей, кавычки и экранированные переносы (\n как два
// символа) попадали в словарь и обучение, и сеть тратила часть ёмкости на
// выучивание JSON-обёртки. Здесь файл разбирается как JSON и из записей
// берётся только текст:
//   * один большой JSON-массив  [ {...}, {...} ]
//   * JSONL (по записи в строке)
//   * объект с массивом записей внутри, напр. {"data": [ ... ]}
// Поля с текстом определяются автоматически (длинные строковые поля,
// встречающиеся в большинстве записей) или задаются переменной окружения
// SDETAI_TEXT_FIELDS="content,text". Если файл не JSON — используется как есть.

#include "json.hpp"
#include <algorithm>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace sdetai {

struct DatasetReport {
    std::string format = "обычный текст";
    size_t records = 0;
    std::vector<std::string> fields;
    size_t raw_chars = 0;
    size_t text_chars = 0;
    std::string sample;
};

// Начало строки не длиннее n байт, но без разрезания UTF-8 символа пополам.
inline std::string utf8_prefix(const std::string& s, size_t n) {
    if (s.size() <= n) return s;
    while (n > 0 && (static_cast<unsigned char>(s[n]) & 0xC0) == 0x80) --n;
    return s.substr(0, n);
}

inline std::vector<std::string> split_fields_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item.erase(0, item.find_first_not_of(" \t\r\n"));
        item.erase(item.find_last_not_of(" \t\r\n") + 1);
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

inline std::string extract_training_text(const std::string& raw, DatasetReport& rep) {
    using json = nlohmann::json;
    rep = DatasetReport{};
    rep.raw_chars = raw.size();

    std::vector<json> records;

    // 1) Файл целиком как один JSON-документ.
    json whole = json::parse(raw, nullptr, false);
    if (!whole.is_discarded()) {
        if (whole.is_array()) {
            rep.format = "JSON-массив";
            records.assign(whole.begin(), whole.end());
        } else if (whole.is_object()) {
            // {"data": [ ... ]} — берём первый массив внутри.
            bool found = false;
            for (auto it = whole.begin(); it != whole.end(); ++it) {
                if (it.value().is_array()) {
                    rep.format = "JSON-объект с массивом \"" + it.key() + "\"";
                    records.assign(it.value().begin(), it.value().end());
                    found = true;
                    break;
                }
            }
            if (!found) {
                rep.format = "один JSON-объект";
                records.push_back(whole);
            }
        }
    } else {
        // 2) JSONL: каждая непустая строка — отдельный JSON.
        std::istringstream in(raw);
        std::string line;
        size_t nonempty = 0;
        std::vector<json> parsed;
        while (std::getline(in, line)) {
            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            ++nonempty;
            json j = json::parse(line, nullptr, false);
            if (!j.is_discarded()) parsed.push_back(std::move(j));
        }
        if (nonempty > 0 && parsed.size() * 10 >= nonempty * 9) {
            rep.format = "JSONL";
            records = std::move(parsed);
        }
    }

    if (records.empty()) {
        rep.text_chars = raw.size();
        rep.sample = utf8_prefix(raw, 300);
        return raw; // не JSON (или пусто) — как раньше
    }
    rep.records = records.size();

    // Какие поля брать.
    std::vector<std::string> fields;
    if (const char* env = std::getenv("SDETAI_TEXT_FIELDS")) fields = split_fields_csv(env);
    if (fields.empty()) {
        struct Stat { size_t count = 0; size_t total = 0; };
        std::map<std::string, Stat> stats;
        std::vector<std::string> order;
        const size_t sample_n = std::min<size_t>(records.size(), 500);
        for (size_t i = 0; i < sample_n; ++i) {
            if (!records[i].is_object()) continue;
            for (auto it = records[i].begin(); it != records[i].end(); ++it) {
                if (!it.value().is_string()) continue;
                if (!stats.count(it.key())) order.push_back(it.key());
                Stat& st = stats[it.key()];
                st.count++;
                st.total += it.value().get_ref<const std::string&>().size();
            }
        }
        for (const auto& k : order) {
            const Stat& st = stats[k];
            if (st.count * 2 >= sample_n && st.total / st.count >= 40) fields.push_back(k);
        }
        if (fields.empty() && !order.empty()) {
            // Ничего не прошло порог — берём поле с наибольшим объёмом текста.
            std::string best = order[0];
            for (const auto& k : order) if (stats[k].total > stats[best].total) best = k;
            fields.push_back(best);
        }
    }
    rep.fields = fields;

    std::string out;
    out.reserve(raw.size() / 2);
    for (const auto& rec : records) {
        size_t before = out.size();
        if (rec.is_string()) {
            out += rec.get_ref<const std::string&>();
        } else if (rec.is_object()) {
            bool first = true;
            for (const auto& f : fields) {
                auto it = rec.find(f);
                if (it == rec.end() || !it->is_string()) continue;
                const std::string& v = it->get_ref<const std::string&>();
                if (v.empty()) continue;
                if (!first) out += "\n";
                out += v;
                first = false;
            }
        }
        if (out.size() > before) out += "\n\n"; // граница документов
    }

    if (out.empty()) { // ничего не нашли — безопаснее вернуть исходный текст
        rep.format += " (текст не найден, использован файл как есть)";
        rep.text_chars = raw.size();
        rep.sample = utf8_prefix(raw, 300);
        return raw;
    }
    rep.text_chars = out.size();
    rep.sample = utf8_prefix(out, 300);
    return out;
}

} // namespace sdetai
