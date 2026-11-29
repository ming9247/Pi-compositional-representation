import json
caps=json.load(open(r"D:\Pi\runs\real\qwen15k\caps_v2.json",encoding="utf-8"))
split=json.load(open(r"D:\Pi\runs\real\qwen15k\split_v2.json",encoding="utf-8"))
meta=json.load(open(r"D:\Pi\runs\scale\cloud\extracted\samples\pi_327m\meta.json",encoding="utf-8"))
sample_caps=sorted({m["caption"] for m in meta})
traincaps={caps[i] for i in split["train"]}
valcaps={caps[i] for i in split["val"]}
testcaps={caps[i] for i in split["test"]}
print("n_sample_caps",len(sample_caps))
print("in_train",sum(c in traincaps for c in sample_caps))
print("in_val15k",sum(c in valcaps for c in sample_caps))
print("in_test15k",sum(c in testcaps for c in sample_caps))
print("in_any15k",sum(c in traincaps|valcaps|testcaps for c in sample_caps))
for c in sample_caps[:20]:
    tag="TRAIN" if c in traincaps else ("VAL" if c in valcaps else ("TEST" if c in testcaps else "NOT_IN_QWEN15K"))
    print(tag, "|", c)
