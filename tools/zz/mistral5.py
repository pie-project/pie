import array, sys
def r(p):
    a = array.array("f"); a.frombytes(open(p, "rb").read()); return [a[i:i+2048] for i in range(0, len(a), 2048)]
D = {k: r(sys.argv[1] + "/" + v + ".bin") for k, v in dict(vk="mistral5-ringed", vkf="mistral5-fresh", cu="cuda-mistral5-ringed", cuf="cuda-mistral5-fresh").items()}
print({k: len(v) for k, v in D.items()})
for a, b in (("vk", "cu"), ("vkf", "cuf"), ("vk", "vkf"), ("cu", "cuf")):
    off = []; same = 0
    for x, y in zip(D[a], D[b]):
        off.append(max(abs(p - q) for p, q in zip(x, y)) / max(map(abs, y))); same += x.index(max(x)) == y.index(max(y))
    print(a, b, "rows", len(off), "argmax same", same, "worst off", round(max(off), 5), "mean", round(sum(off)/len(off), 5), "first", [round(o, 4) for o in off[:8]])
