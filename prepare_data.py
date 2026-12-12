#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SdetAI: подготовка данных (запускается на Kaggle).

Делает три вещи:
  1. Берёт срезы открытых датасетов потоком (без скачивания целиком):
       - предобучение: русский веб-текст, английский текст, код;
       - инструкции: русские + английские (+ твой data.jsonl в формате Alpaca);
       - терминальный агент: короткие траектории "думаю -> команда -> вывод".
  2. Обучает ОДИН общий токенизатор (byte-level BPE, 32 тыс. токенов) на смеси
     русского, английского и кода + служебные токены для агента и будущего поиска.
  3. Превращает всё в бинарные файлы токенов (uint16) для обучения на GPU:
       out/pretrain/<источник>_000.bin ...      (+ *_val.bin — проверочная часть)
       out/sft/<источник>_000.bin + .mask       (mask=1 там, где учим ответ ассистента)
       out/tokenizer.json, out/manifest.json

Запуск:
  python prepare_data.py --selftest                      # проверка без интернета (секунды)
  python prepare_data.py --scale 1                       # ~120 млн токенов предобучения
  python prepare_data.py --scale 1 --local-alpaca /kaggle/input/<твой-датасет>/data.jsonl

Какой-то источник не открылся (нет доступа, другое имя) — он пропускается с понятным
сообщением, остальное продолжается.
"""
import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Служебные токены. Порядок фиксирован: id = позиция в списке.
# <|search|> оставлен для будущей маленькой поисковой модели.
# --------------------------------------------------------------------------
SPECIAL_TOKENS = [
    "<|pad|>", "<|eos|>",
    "<|system|>", "<|user|>", "<|assistant|>",
    "<|think|>", "<|/think|>",
    "<|bash|>", "<|/bash|>",
    "<|out|>",
    "<|search|>", "<|/search|>",
]
TAG_MAP = {  # теги из датасетов -> служебные токены
    "<think>": "<|think|>", "</think>": "<|/think|>",
    "<bash>": "<|bash|>", "</bash>": "<|/bash|>",
}
ROLE_TOKEN = {
    "system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|out|>",
}
ROLE_ALIASES = {
    "human": "user", "user": "user", "prompter": "user", "question": "user",
    "gpt": "assistant", "assistant": "assistant", "bot": "assistant", "model": "assistant",
    "system": "system",
    "tool": "tool", "observation": "tool", "function": "tool", "ipython": "tool", "environment": "tool",
}

# --------------------------------------------------------------------------
# Источники. budget — целевое число токенов при --scale 1.
# candidates пробуются: mode="first" — берём первый, который открылся;
# mode="all" — используем все открывшиеся, делим бюджет поровну.
# Названия датасетов взяты из описаний открытых проектов; если какое-то
# изменилось или закрыто доступом — скрипт просто напишет об этом и пойдёт дальше.
# --------------------------------------------------------------------------
SOURCES = [
    dict(name="ru_web", kind="pretrain", budget=40_000_000, mode="first", extract="text",
         candidates=[dict(kind="hf", path="HuggingFaceFW/fineweb-2", name="rus_Cyrl", split="train")]),
    dict(name="ru_wiki", kind="pretrain", budget=8_000_000, mode="first", extract="text",
         candidates=[dict(kind="hf", path="wikimedia/wikipedia", name="20231101.ru", split="train")]),
    dict(name="en_text", kind="pretrain", budget=20_000_000, mode="first", extract="text",
         candidates=[dict(kind="hf", path="HuggingFaceTB/smollm-corpus", name="cosmopedia-v2", split="train"),
                     dict(kind="hf", path="HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train")]),
    dict(name="code", kind="pretrain", budget=60_000_000, mode="first", extract="code",
         candidates=[dict(kind="hf", path="codeparrot/github-code-clean", name=None, split="train"),
                     dict(kind="hf", path="HuggingFaceCode/stack-v3-train", name=None, split="train"),
                     dict(kind="hf", path="bigcode/the-stack-smol", name=None, split="train")]),
    dict(name="ru_instr", kind="chat", budget=25_000_000, mode="all",
         candidates=[dict(kind="hf", path="Vikhrmodels/GrandMaster-PRO-MAX", name=None, split="train"),
                     dict(kind="hf", path="Vikhrmodels/Veles-2.5", name=None, split="train"),
                     dict(kind="hf", path="IlyaGusev/saiga_scored", name=None, split="train"),
                     dict(kind="hf", path="Den4ikAI/russian_instructions_2", name=None, split="train")]),
    dict(name="en_code_instr", kind="chat", budget=20_000_000, mode="all",
         candidates=[dict(kind="hf", path="sahil2801/CodeAlpaca-20k", name=None, split="train"),
                     dict(kind="hf", path="iamtarun/code_instructions_120k_alpaca", name=None, split="train")]),
    dict(name="agent_terminal", kind="chat", budget=20_000_000, mode="all",
         candidates=[dict(kind="hf", path="prometheus04/microagent-train-v2", name=None, split="train"),
                     dict(kind="hf", path="Lite-Coder/LiteCoder-SFT-Terminal-preview", name=None, split="train"),
                     # оригинал от NVIDIA (очень большой, траектории в среднем ~17 тыс. токенов):
                     # через --max-example-tokens пройдут только короткие, читается потоком
                     dict(kind="hf", path="nvidia/Nemotron-Terminal-Corpus", name=None, split="train")]),
]

VAL_EVERY = 200          # каждый 200-й документ -> проверочная часть
SHARD_TOKENS = 50_000_000


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------
# Чтение строк из источников
# --------------------------------------------------------------------------
def open_stream(cand):
    """Возвращает итератор строк (dict) из HF-датасета (потоком) или из локального файла."""
    if cand["kind"] == "local":
        p = Path(cand["file"])
        raw = p.read_text(encoding="utf-8")
        try:
            data = json.loads(raw)                      # один JSON (массив или объект с массивом)
            if isinstance(data, dict):
                for v in data.values():
                    if isinstance(v, list):
                        data = v
                        break
            return iter(data if isinstance(data, list) else [data])
        except json.JSONDecodeError:
            return (json.loads(l) for l in raw.splitlines() if l.strip())  # JSONL
    from datasets import load_dataset                    # импорт здесь: для --selftest не нужен
    kwargs = {}
    if cand.get("name"):
        kwargs["name"] = cand["name"]
    return iter(load_dataset(cand["path"], split=cand["split"], streaming=True, **kwargs))


def good_code(text):
    if not (200 <= len(text) <= 200_000):
        return False
    return max((len(l) for l in text.splitlines()), default=0) <= 1000   # без минифицированных файлов


def extract_texts(row, how):
    """Из строки датасета достаёт 0..N текстов для предобучения."""
    out = []
    files = row.get("files")
    if isinstance(files, list):                           # репозиторий со списком файлов (Stack v3)
        for f in files:
            if isinstance(f, dict) and isinstance(f.get("content"), str):
                if f.get("license_type") in (None, "permissive"):
                    out.append(f["content"])
    else:
        for key in ("text", "content", "code"):
            if isinstance(row.get(key), str):
                out.append(row[key])
                break
    if how == "code":
        out = [t for t in out if good_code(t)]
    return [t for t in out if len(t.strip()) > 0]


def norm_role(r):
    return ROLE_ALIASES.get(str(r).lower().strip())


def row_to_messages(row):
    """Приводит запись датасета инструкций/агента к списку [{role, content}]."""
    for key in ("messages", "conversation", "conversations", "dialog", "chat"):
        v = row.get(key)
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                continue
        if isinstance(v, list) and v and isinstance(v[0], dict):
            msgs = []
            for m in v:
                role = norm_role(m.get("role") or m.get("from") or m.get("speaker") or "")
                content = m.get("content", m.get("value", m.get("text")))
                if role is None or not isinstance(content, str) or not content.strip():
                    return None
                msgs.append({"role": role, "content": content})
            return msgs or None
    pairs = [("instruction", "output"), ("prompt", "response"), ("prompt", "completion"),
             ("question", "answer"), ("instruction", "response"), ("input", "output")]
    for q, a in pairs:
        if isinstance(row.get(q), str) and isinstance(row.get(a), str) and row[q].strip() and row[a].strip():
            user = row[q]
            extra = row.get("input") if q == "instruction" else None
            if isinstance(extra, str) and extra.strip():
                user = user + "\n\n" + extra
            return [{"role": "user", "content": user}, {"role": "assistant", "content": row[a]}]
    return None


def convert_tags(s):
    for a, b in TAG_MAP.items():
        s = s.replace(a, b)
    return s


# --------------------------------------------------------------------------
# Токенизатор
# --------------------------------------------------------------------------
def sample_texts(src, cand, max_chars):
    """Тексты для обучения токенизатора (до max_chars символов)."""
    total = 0
    for row in open_stream(cand):
        if src["kind"] == "chat":
            msgs = row_to_messages(row)
            texts = ["\n".join(convert_tags(m["content"]) for m in msgs)] if msgs else []
        else:
            texts = extract_texts(row, src["extract"])
        for t in texts:
            yield t
            total += len(t)
        if total >= max_chars:
            return


def train_tokenizer(sources, scale, out_dir, vocab_size, sample_mb):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, decoders, trainers

    def iterator():
        for src in sources:
            # доля символов на источник: пропорциональна бюджету, но не больше sample_mb
            want = int(min(sample_mb * 1_000_000, src["budget"] * scale * 4 * 0.35))
            used = 0
            for cand in src["candidates"]:
                try:
                    got = 0
                    for t in sample_texts(src, cand, want):
                        got += len(t)
                        yield t
                    used += 1
                    log(f"  [токенизатор] {src['name']} <- {describe(cand)}: {got/1e6:.1f} млн символов")
                    if src["mode"] == "first":
                        break
                except Exception as e:
                    log(f"  [токенизатор] {src['name']}: {describe(cand)} недоступен ({type(e).__name__}: {str(e)[:120]})")
            if used == 0:
                log(f"  [токенизатор] ВНИМАНИЕ: для {src['name']} не нашлось ни одного источника")

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False, min_frequency=2)
    log("Обучение токенизатора...")
    tok.train_from_iterator(iterator(), trainer)
    path = out_dir / "tokenizer.json"
    tok.save(str(path))
    log(f"Токенизатор сохранён: {path} (словарь {tok.get_vocab_size()})")
    return tok


def describe(cand):
    return cand.get("path") or cand.get("file")


# --------------------------------------------------------------------------
# Запись шардов
# --------------------------------------------------------------------------
class ShardWriter:
    def __init__(self, directory, prefix, with_mask=False):
        self.dir, self.prefix, self.with_mask = Path(directory), prefix, with_mask
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ids, self.mask, self.n, self.idx, self.total, self.files = [], [], 0, 0, 0, []

    def add(self, ids, mask=None):
        self.ids.append(np.asarray(ids, dtype=np.uint16))
        if self.with_mask:
            self.mask.append(np.asarray(mask, dtype=np.uint8))
        self.n += len(ids)
        self.total += len(ids)
        if self.n >= SHARD_TOKENS:
            self.flush()

    def flush(self):
        if not self.ids:
            return
        name = f"{self.prefix}_{self.idx:03d}.bin"
        np.concatenate(self.ids).tofile(self.dir / name)
        if self.with_mask:
            np.concatenate(self.mask).tofile(self.dir / (name + ".mask"))
        self.files.append(name)
        self.ids, self.mask, self.n, self.idx = [], [], 0, self.idx + 1


# --------------------------------------------------------------------------
# Обработка источников
# --------------------------------------------------------------------------
def encode_chat(tok, ids_of, msgs):
    """Сообщения -> (токены, маска). Маска=1 только на ответах ассистента (+ <|eos|> после них)."""
    contents = [convert_tags(m["content"]) for m in msgs]
    encs = tok.encode_batch(contents)
    ids, mask = [], []
    for m, e in zip(msgs, encs):
        ids.append(ids_of[ROLE_TOKEN[m["role"]]])
        mask.append(0)
        ids.extend(e.ids)
        mask.extend([1 if m["role"] == "assistant" else 0] * len(e.ids))
        if m["role"] == "assistant":
            ids.append(ids_of["<|eos|>"])
            mask.append(1)
    return ids, mask


def run_part(src, cand, tok, out_dir, budget, max_example_tokens, tag):
    ids_of = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}
    eos = ids_of["<|eos|>"]
    is_chat = src["kind"] == "chat"
    sub = out_dir / ("sft" if is_chat else "pretrain")
    train = ShardWriter(sub, tag, with_mask=is_chat)
    val = ShardWriter(sub, tag + "_val", with_mask=is_chat)
    docs = dropped = 0
    buf = []
    t0 = time.time()

    def handle(items):
        nonlocal docs, dropped
        if is_chat:
            for msgs in items:
                ids, mask = encode_chat(tok, ids_of, msgs)
                if len(ids) > max_example_tokens or not any(mask):
                    dropped += 1
                    continue
                w = val if docs % VAL_EVERY == 0 else train
                w.add(ids, mask)
                docs += 1
        else:
            encs = tok.encode_batch(items)
            for e in encs:
                if len(e.ids) < 16:
                    continue
                w = val if docs % VAL_EVERY == 0 else train
                w.add(e.ids + [eos], None)
                docs += 1

    for row in open_stream(cand):
        if is_chat:
            msgs = row_to_messages(row)
            if msgs:
                buf.append(msgs)
        else:
            buf.extend(extract_texts(row, src["extract"]))
        if len(buf) >= 256:
            handle(buf)
            buf = []
            if train.total + val.total >= budget:
                break
    if buf and train.total + val.total < budget:
        handle(buf)
    train.flush()
    val.flush()
    toks = train.total + val.total
    log(f"  {tag}: {docs} документов, {toks/1e6:.2f} млн токенов за {time.time()-t0:.0f} с"
        + (f", отброшено слишком длинных/без ответа: {dropped}" if is_chat else ""))
    return dict(dataset=describe(cand), docs=docs, tokens=toks, dropped=dropped,
                files=train.files, val_files=val.files)


def process_source(src, tok, out_dir, scale, max_example_tokens):
    budget = int(src["budget"] * scale)
    result = dict(kind=src["kind"], budget=budget, parts=[])
    cands = src["candidates"]
    per_part = budget if src["mode"] == "first" else max(1, budget // max(1, len(cands)))
    for i, cand in enumerate(cands):
        tag = f"{src['name']}{'' if src['mode']=='first' else '_' + str(i)}"
        try:
            part = run_part(src, cand, tok, out_dir, per_part, max_example_tokens, tag)
        except Exception as e:
            log(f"  {src['name']}: {describe(cand)} пропущен ({type(e).__name__}: {str(e)[:160]})")
            continue
        if part["tokens"] == 0:
            log(f"  {src['name']}: {describe(cand)} открылся, но подходящих записей нет")
            continue
        result["parts"].append(part)
        if src["mode"] == "first":
            break
    result["tokens"] = sum(p["tokens"] for p in result["parts"])
    if not result["parts"]:
        log(f"  !!! {src['name']}: ни один источник не сработал — этот раздел будет пустым")
    return result


# --------------------------------------------------------------------------
# Самопроверка без интернета
# --------------------------------------------------------------------------
def selftest_sources(tmp):
    rnd = random.Random(1)
    ru = "сеть данные код терминал команда файл ошибка запуск проверка модель обучение токен слово функция список".split()
    en = "network data code terminal command file error launch check model training token word function list".split()
    py = ["def add(a, b):\n    return a + b\n", "for i in range(10):\n    print(i)\n",
          "class A:\n    def __init__(self):\n        self.x = 1\n"]
    d = Path(tmp)
    (d / "ru.jsonl").write_text("\n".join(json.dumps({"text": " ".join(rnd.choices(ru, k=60))}, ensure_ascii=False) for _ in range(300)), encoding="utf-8")
    (d / "en.jsonl").write_text("\n".join(json.dumps({"text": " ".join(rnd.choices(en, k=60))}) for _ in range(300)), encoding="utf-8")
    (d / "code.jsonl").write_text("\n".join(json.dumps({"content": "# file %d\n" % i + "".join(rnd.choices(py, k=12))}) for i in range(300)), encoding="utf-8")
    (d / "alpaca.json").write_text(json.dumps([{"instruction": "Напиши функцию сложения двух чисел и покажи пример вызова.", "input": "", "output": "def add(a, b):\n    return a + b\n\nprint(add(1, 2))"} for _ in range(250)], ensure_ascii=False), encoding="utf-8")
    (d / "agent.jsonl").write_text("\n".join(json.dumps({"messages": [
        {"role": "system", "content": "You are a terminal agent."},
        {"role": "user", "content": "Show files in the current folder"},
        {"role": "assistant", "content": "<think>list the directory</think>\n<bash>ls -la</bash>"},
        {"role": "tool", "content": "total 0\nfile1.txt\nfile2.txt"},
        {"role": "assistant", "content": "<think>done</think>\nThere are two files."}]}) for _ in range(250)), encoding="utf-8")
    L = lambda f: dict(kind="local", file=str(d / f))
    return [
        dict(name="ru_web", kind="pretrain", budget=20_000, mode="first", extract="text", candidates=[L("ru.jsonl")]),
        dict(name="en_text", kind="pretrain", budget=20_000, mode="first", extract="text", candidates=[L("en.jsonl")]),
        dict(name="code", kind="pretrain", budget=20_000, mode="first", extract="code", candidates=[L("code.jsonl")]),
        dict(name="instr", kind="chat", budget=20_000, mode="all", candidates=[L("alpaca.json")]),
        dict(name="agent_terminal", kind="chat", budget=20_000, mode="all", candidates=[L("agent.jsonl")]),
    ]


# --------------------------------------------------------------------------
def hf_login():
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            token = None
    if token:
        try:
            from huggingface_hub import login
            login(token=token)
            log("Вход в Hugging Face выполнен (токен найден).")
        except Exception as e:
            log(f"Не удалось войти в Hugging Face: {e}")
    else:
        log("Токен Hugging Face не найден: закрытые датасеты (если такие есть) будут пропущены.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/sdetai_data" if Path("/kaggle").exists() else "./sdetai_data")
    ap.add_argument("--scale", type=float, default=1.0, help="множитель бюджетов токенов (1 = ~120 млн предобучения)")
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--tok-sample-mb", type=int, default=60, help="сколько МБ текста на источник для токенизатора")
    ap.add_argument("--max-example-tokens", type=int, default=4096, help="длиннее — пример инструкции/траектории отбрасывается")
    ap.add_argument("--local-alpaca", default=None, help="путь к твоему data.jsonl (Alpaca) — добавится в инструкции")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    assert args.vocab_size <= 65535, "токены хранятся как uint16"
    tmp = None
    sources = [dict(s) for s in SOURCES]
    if args.selftest:
        tmp = tempfile.mkdtemp()
        sources = selftest_sources(tmp)
        args.out, args.scale, args.vocab_size, args.tok_sample_mb = os.path.join(tmp, "out"), 1.0, 1000, 5
    else:
        hf_login()
        if args.local_alpaca:
            for s in sources:
                if s["name"] == "en_code_instr":
                    s["candidates"] = [dict(kind="local", file=args.local_alpaca)] + s["candidates"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = train_tokenizer(sources, args.scale, out, args.vocab_size, args.tok_sample_mb)
    manifest = dict(vocab_size=tok.get_vocab_size(),
                    special_tokens={t: tok.token_to_id(t) for t in SPECIAL_TOKENS},
                    dtype="uint16", sources={})
    for src in sources:
        log(f"Источник {src['name']} ({src['kind']}), бюджет {int(src['budget']*args.scale)/1e6:.1f} млн токенов")
        manifest["sources"][src["name"]] = process_source(src, tok, out, args.scale, args.max_example_tokens)
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    pre = sum(v["tokens"] for v in manifest["sources"].values() if v["kind"] == "pretrain")
    sft = sum(v["tokens"] for v in manifest["sources"].values() if v["kind"] == "chat")
    log(f"\nГОТОВО. Предобучение: {pre/1e6:.1f} млн токенов, инструкции/агент: {sft/1e6:.1f} млн токенов.")
    log(f"Файлы: {out}")
    if args.selftest:
        log(f"(самопроверка, временная папка: {tmp})")


if __name__ == "__main__":
    main()
