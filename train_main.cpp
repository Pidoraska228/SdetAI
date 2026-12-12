#include "bpe_tokenizer.hpp"
#include "sparse_dynamic_nn.hpp"
#include "training.hpp"
#include "dataset_loader.hpp"
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <cstdlib>

int main() {
    std::cout << "=== Запуск цикла обучения SdetAI ===" << std::endl;

    // 1. Чтение датасета
    std::string data_path = "data/data.jsonl";
    if (!std::filesystem::exists(data_path)) {
        if (std::filesystem::exists("../data/data.jsonl")) {
            data_path = "../data/data.jsonl";
        } else {
            std::cerr << "Ошибка: Не найден файл данных data/data.jsonl!" << std::endl;
            return 1;
        }
    }

    std::cout << "Чтение данных из " << data_path << "..." << std::endl;
    std::ifstream file(data_path);
    if (!file.is_open()) {
        std::cerr << "Не удалось открыть файл данных!" << std::endl;
        return 1;
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    std::string text_data = buffer.str();
    std::cout << "Загружено символов: " << text_data.size() << std::endl;

    // Берём из JSON только текст (без скобок, названий полей и экранирования).
    {
        sdetai::DatasetReport rep;
        text_data = sdetai::extract_training_text(text_data, rep);
        std::cout << "Формат данных: " << rep.format << " | записей: " << rep.records << " | поля с текстом: ";
        if (rep.fields.empty()) std::cout << "(не используются)";
        for (size_t i = 0; i < rep.fields.size(); ++i) std::cout << (i ? ", " : "") << rep.fields[i];
        std::cout << "\nСимволов после очистки: " << rep.text_chars << " (из " << rep.raw_chars << ")"
                  << "\nНачало текста для обучения:\n----\n" << rep.sample << "\n----" << std::endl;
    }

    std::filesystem::create_directories("data");

    // 2. Токенизатор: обучаем ТОЛЬКО если словаря ещё нет.
    //
    //    ВАЖНО: раньше токенизатор переобучался заново на каждом
    //    запуске. BPE-словарь зависит от данных и не гарантированно
    //    даёт одинаковые id токенов между запусками (тем более если
    //    датасет со временем растёт). Если id токенов "плывут", а
    //    веса сети загружены из чекпоинта прошлого запуска — сеть
    //    обучалась на других id, и продолжение обучения становится
    //    некорректным (тот же id может значить другой кусок текста).
    //    Поэтому словарь фиксируется один раз и переиспользуется.
    sdetai::BPETokenizer tokenizer;
    const size_t vocab_cap = static_cast<size_t>(sdetai::TokenizerConfig{}.vocab_size);
    const std::string vocab_path = "data/vocab.bin";
    bool vocab_ready = false;
    if (std::filesystem::exists(vocab_path) && tokenizer.load(vocab_path)) {
        if (tokenizer.size() > vocab_cap) {
            // Словарь от старой версии (без ограничения размера): сеть под
            // него слишком большая и не влезет в лимит GitHub на файл.
            std::cout << "Словарь " << vocab_path << " слишком большой (" << tokenizer.size()
                      << " > " << vocab_cap << ") — пересобираем с ограничением." << std::endl;
            tokenizer = sdetai::BPETokenizer();
        } else {
            std::cout << "Словарь загружен из " << vocab_path << " (" << tokenizer.size()
                      << " токенов, переобучение пропущено)." << std::endl;
            vocab_ready = true;
        }
    }
    if (!vocab_ready) {
        std::cout << "\nШаг 1: Обучение токенизатора (самые частые слова, максимум "
                  << vocab_cap << ")..." << std::endl;
        tokenizer.train(text_data);
        tokenizer.save(vocab_path);
        std::cout << "Словарь сохранён в " << vocab_path << " (" << tokenizer.size() << " токенов)." << std::endl;
    }

    // 3. Токенизация
    std::cout << "\nШаг 2: Токенизация текста..." << std::endl;
    auto tokens = tokenizer.encode(text_data);
    std::cout << "Получено токенов: " << tokens.size() << std::endl;

    // Доля неизвестных слов — чтобы сразу видеть, не слишком ли урезан словарь.
    {
        size_t unk = 0;
        for (int32_t t : tokens) if (t == sdetai::TOKEN_UNK) ++unk;
        std::cout << "Доля <unk> в данных: " << (100.0 * unk / std::max<size_t>(1, tokens.size()))
                  << "% (словарь " << tokenizer.size() << " токенов)" << std::endl;
    }

    size_t max_tokens = 500000; // SDETAI_MAX_TOKENS переопределяет
    if (const char* v = std::getenv("SDETAI_MAX_TOKENS")) {
        const long long n = std::atoll(v);
        if (n > 0) max_tokens = static_cast<size_t>(n);
    }
    if (tokens.size() > max_tokens) {
        tokens.resize(max_tokens);
        std::cout << "Для стабильности обучения взяты первые " << max_tokens << " токенов." << std::endl;
    }

    // 4. Сеть: подгружаем чекпоинт прошлого запуска, если он есть.
    //
    //    ВАЖНО: раньше load_weights() не вызывался нигде в проекте —
    //    каждый запуск создавал новую случайную сеть и весь прогресс
    //    предыдущих запусков полностью терялся, несмотря на то что
    //    data/weights.bin коммитился обратно в репозиторий.
    const std::string weights_path = "data/weights.bin";
    // Размер выходной проекции = размер словаря токенизатора.
    sparse_nn::SparseDynamicNetwork net(0.1f, tokenizer.size());
    const bool weights_exist = std::filesystem::exists(weights_path);
    if (weights_exist && net.load_weights(weights_path)) {
        std::cout << "\nЗагружен чекпоинт " << weights_path
                  << " — пройдено эпох: " << net.completed_epochs() << std::endl;
    } else {
        if (weights_exist) {
            std::cout << "\n!!! ВНИМАНИЕ: " << weights_path << " существует, но НЕ загрузился"
                      << " (другой формат или размер словаря) — обучение начнётся с нуля,"
                      << " старый файл будет перезаписан." << std::endl;
        }
        std::cout << "\nЧекпоинт не найден (или формат/словарь не совпал — файлы старой"
                  << " версии с регрессией по id токена не загружаются) — старт с новой"
                  << " случайной сети (эпоха 0)." << std::endl;
    }

    // Сколько эпох проходить максимум за этот запуск — реальным
    // ограничителем теперь служит бюджет времени ниже (программа сама
    // аккуратно остановится и сохранится), а не число эпох. Ставим
    // высокий потолок (99), чтобы, если скорость вдруг окажется
    // достаточной для нескольких эпох за один запуск, обучение не
    // останавливалось искусственно раньше времени.
    int epochs_this_run = 99;
    if (const char* env_epochs = std::getenv("SDETAI_EPOCHS_PER_RUN")) {
        epochs_this_run = std::max(1, std::atoi(env_epochs));
    }

    // Бюджет времени на весь запуск (в минутах) — по истечении
    // программа сама аккуратно остановится (с полным, не обрезанным
    // чекпоинтом), не дожидаясь жёсткого убийства процесса воркфлоу по
    // timeout-minutes. По умолчанию 320 минут (5ч20м) — с запасом
    // относительно timeout-minutes: 350 в workflow, чтобы успели
    // отработать шаги commit/upload после завершения программы.
    double time_budget_seconds = 320.0 * 60.0;
    if (const char* env_budget = std::getenv("SDETAI_TIME_BUDGET_MINUTES")) {
        time_budget_seconds = std::max(1.0, std::atof(env_budget)) * 60.0;
    }

    std::cout << "\nШаг 3: Обучение весов сети (Trainer), бюджет времени "
              << (time_budget_seconds / 60.0) << " мин, максимум "
              << epochs_this_run << " эпох в этом запуске..." << std::endl;
    // Круги "размышления" на токен (по умолчанию берётся из чекпоинта, а для
    // нового обучения = 1). На тестах цикл не дал заметного выигрыша сверх
    // skip-связи, зато стоит времени в k раз — включать осознанно.
    if (const char* v = std::getenv("SDETAI_THINK_STEPS")) net.set_think_steps(static_cast<uint32_t>(std::max(1, std::atoi(v))));
    std::cout << "Кругов размышления на токен: " << net.think_steps()
              << " | skip-связь токен->логиты: включена" << std::endl;

    // Параметры AdamW; переменные окружения переопределяют значения по умолчанию.
    // (Воркфлоу уже выставляет SDETAI_LEARNING_RATE — раньше он нигде не читался.)
    sdetai::TrainerConfig tcfg;
    if (const char* v = std::getenv("SDETAI_LEARNING_RATE")) tcfg.learning_rate = static_cast<float>(std::atof(v));
    if (const char* v = std::getenv("SDETAI_WEIGHT_DECAY")) tcfg.weight_decay = static_cast<float>(std::atof(v));
    if (const char* v = std::getenv("SDETAI_BATCH")) tcfg.batch_size = static_cast<size_t>(std::max(1, std::atoi(v)));
    if (const char* v = std::getenv("SDETAI_WARMUP_STEPS")) tcfg.warmup_steps = static_cast<size_t>(std::max(1, std::atoi(v)));
    sdetai::Trainer trainer(net, tcfg);
    trainer.train_on_tokens(
        tokens, epochs_this_run, weights_path,
        /*checkpoint_every_n=*/20000, time_budget_seconds
    );

    std::cout << "\n=== Запуск обучения завершён. Всего пройдено эпох: "
              << net.completed_epochs() << " ===" << std::endl;
    return 0;
}
