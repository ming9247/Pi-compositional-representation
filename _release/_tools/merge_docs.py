# -*- coding: utf-8 -*-
"""Version close-out: merge pre-registration + result doc pairs.
Usage:
  python merge_docs.py dry      # show plan only
  python merge_docs.py merge    # perform merge (append others into base, delete others)
  python merge_docs.py rewrite  # rewrite links across md files
  python merge_docs.py check    # verify markdown link targets exist
"""
import os, re, sys, io

ROOT = r"D:\Pi"
DOCS = os.path.join(ROOT, "docs")

# groups: (base_file, [other_files])  order preserved
GROUPS = [
    ("63_受控合成图像基准_预注册_v1.md", ["64_受控合成图像基准_结果.md"]),
    ("66_形状颜色因子化tokenizer_预注册_v1.md", ["67_形状颜色因子化tokenizer_结果.md"]),
    ("68_Generator条件分离与对象绑定_预注册_v1.md", ["69_Generator条件分离与对象绑定_结果.md"]),
    ("70_形状颜色因子化A2修复_预注册_v1.md", ["71_形状颜色因子化A2修复_结果.md"]),
    ("72_Pi生成器适配_预注册_v1.md", ["73_Pi生成器适配_结果.md"]),
    ("76_M2_本地过门_预注册_v1.md", ["77_M2_本地过门_结果.md"]),
    ("78_M3_云端放大_预注册_v1.md", ["79_M3_云端放大_结果.md"]),
    ("80_M3b_同规模DiT对照_预注册_v1.md", ["81_M3b_同规模DiT对照_结果.md"]),
    ("82_放大训练_Scale1_预注册_v1.md", ["83_放大训练结果.md"]),
    ("86_衍生方向_训练加速与同caption多图_计划.md", ["87_qwen_multiplicity_先导报告.md", "88_方向B_同caption多图_预注册_v1.md"]),
]

def read(p):
    with io.open(p, "r", encoding="utf-8") as f:
        return f.read()

def write(p, s):
    with io.open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)

def demote(text):
    out = []
    for line in text.split("\n"):
        m = re.match(r"^(#{1,5})(\s.*)$", line)
        if m:
            out.append("#" + line)
        else:
            out.append(line)
    return "\n".join(out)

def build_merged(base_text, others):
    base_text = base_text.rstrip("\n")
    first_nl = base_text.find("\n")
    if first_nl == -1:
        head, body = base_text, ""
    else:
        head, body = base_text[:first_nl], base_text[first_nl+1:]
    note = "\n> 本文档为「预注册 + 结果」合并稿（版本收尾 2026-11-29）：原结果文档内容已并入下文，原结果文档编号已归并至本文档。\n"
    parts = [head, note, body.rstrip("\n")]
    for o in others:
        btext = read(os.path.join(DOCS, o))
        parts.append("\n\n---\n\n")
        parts.append(demote(btext.rstrip("\n")))
    return "\n".join(parts).rstrip("\n") + "\n"

def do_dry():
    for base, others in GROUPS:
        bp = os.path.join(DOCS, base)
        print("MERGE:", base, "<=", others)
        for o in others:
            op = os.path.join(DOCS, o)
            print("     ", o, "exists=", os.path.exists(op), "bytes=", os.path.getsize(op) if os.path.exists(op) else -1)

def do_merge():
    for base, others in GROUPS:
        bp = os.path.join(DOCS, base)
        text = build_merged(read(bp), others)
        write(bp, text)
        for o in others:
            op = os.path.join(DOCS, o)
            if os.path.exists(op):
                os.remove(op)
        print("merged ->", base, " (deleted", others, ")")

def iter_md_files():
    # all md under docs plus root README.md
    for dirpath, dirs, files in os.walk(DOCS):
        for fn in files:
            if fn.lower().endswith(".md"):
                yield os.path.join(dirpath, fn)
    rp = os.path.join(ROOT, "README.md")
    if os.path.exists(rp):
        yield rp

def do_rewrite():
    fnmap = {}
    nummap = {}
    for base, others in GROUPS:
        bnum = base[:2]
        for o in others:
            fnmap[o] = base
            nummap[o[:2]] = bnum
    changed = 0
    for p in iter_md_files():
        s = read(p)
        orig = s
        # 1) exact filename replacements
        for old, new in fnmap.items():
            s = s.replace(old, new)
        # 2) docs/NN -> docs/AA (numeric, boundary)
        for b, a in nummap.items():
            s = re.sub(r"(?<![0-9])docs/%s(?![0-9])" % b, "docs/%s" % a, s)
        # 3) range forms docs/AA–BB etc
        for base, others in GROUPS:
            a = base[:2]
            for o in others:
                b = o[:2]
                s = re.sub(r"docs/%s\s*[–\-/、]\s*%s" % (a, b), "docs/%s" % a, s)
        if s != orig:
            write(p, s)
            changed += 1
    print("rewrite: files changed =", changed)

def do_check():
    missing = []
    link_re = re.compile(r"\]\(([^)]+\.md)(?:#[^)]*)?\)")
    for p in iter_md_files():
        s = read(p)
        base = os.path.dirname(p)
        for m in link_re.finditer(s):
            target = m.group(1).strip()
            if target.startswith("http"):
                continue
            target = target.split()[0]
            tp = os.path.normpath(os.path.join(base, target))
            if not os.path.exists(tp):
                missing.append((p.replace(ROOT+"\\",""), target))
    if not missing:
        print("CHECK: all markdown links resolve OK")
    else:
        print("CHECK: %d missing targets" % len(missing))
        for p, t in missing:
            print("  MISSING:", p, "->", t)

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "dry"
    {"dry": do_dry, "merge": do_merge, "rewrite": do_rewrite, "check": do_check}[cmd]()
