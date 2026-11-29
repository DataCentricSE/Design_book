"""Replace 'a/az \\ref{x}' in Hungarian chapters by \\azr{x} / \\Azr{x} (article chosen by LaTeX)."""
import re, sys
pat = re.compile(r'(?<![\w\\])(a|az|A|Az)(\s|~)+\\ref\{([^}]+)\}')
for p in sys.argv[1:]:
    s = open(p, encoding='utf8').read()
    n = len(pat.findall(s))
    s = pat.sub(lambda m: ('\\Azr{' if m.group(1)[0] == 'A' else '\\azr{') + m.group(3) + '}', s)
    open(p, 'w', encoding='utf8').write(s)
    print(p, n)
