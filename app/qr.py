"""A small QR code encoder (standard library only), for the web app's address on the terminal: a phone's camera
opens it instead of someone typing an IP address. Byte mode, error correction level L, versions 1 to 5 (up to 106
bytes: an address is about 40), the mask chosen by the standard's penalty rules.

  matrix(text)   the modules as rows of booleans (True: dark), without the quiet zone; None if the text is too long
  terminal(text) the code as lines for a terminal, black on white whatever its theme (two modules per character row)
"""
# version: (data codewords, error correction codewords); one block each, so nothing is interleaved
VERSIONS = {1: (19, 7), 2: (34, 10), 3: (55, 15), 4: (80, 20), 5: (108, 26)}
MASKS = (lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0,
         lambda x, y: (x + y) % 3 == 0, lambda x, y: (x // 3 + y // 2) % 2 == 0,
         lambda x, y: x * y % 2 + x * y % 3 == 0, lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0,
         lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0)


def _mul(x, y):
    """The product of two elements of GF(256) (the QR polynomial, 0x11D)."""
    z = 0
    for i in range(7, -1, -1):
        z = (z << 1) ^ ((z >> 7) * 0x11D)
        z ^= ((y >> i) & 1) * x
    return z


def _error_correction(data, n):
    """The n Reed-Solomon codewords for these data codewords."""
    gen, root = [0] * (n - 1) + [1], 1
    for _ in range(n):
        for j in range(n):
            gen[j] = _mul(gen[j], root)
            if j + 1 < n:
                gen[j] ^= gen[j + 1]
        root = _mul(root, 2)
    rem = [0] * n
    for b in data:
        factor = b ^ rem.pop(0)
        rem.append(0)
        for i, coef in enumerate(gen):
            rem[i] ^= _mul(coef, factor)
    return rem


def _codewords(payload, version):
    room, ec = VERSIONS[version]
    bits = [0, 1, 0, 0] + [(len(payload) >> i) & 1 for i in range(7, -1, -1)]  # byte mode, then the length
    for b in payload:
        bits += [(b >> i) & 1 for i in range(7, -1, -1)]
    bits += [0] * min(4, room * 8 - len(bits))
    bits += [0] * (-len(bits) % 8)
    data = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    data += [(0xEC, 0x11)[i % 2] for i in range(room - len(data))]
    return data + _error_correction(data, ec)


def _penalty(m):
    """The standard's four penalty rules: long runs, 2x2 blocks, finder-like patterns, an uneven share of dark."""
    size, score = len(m), 0
    lines = ["".join("1" if v else "0" for v in row) for row in m]
    lines += ["".join("1" if m[y][x] else "0" for y in range(size)) for x in range(size)]
    for line in lines:
        run = 1
        for a, b in zip(line, line[1:] + "x"):
            if a == b:
                run += 1
            else:
                score += run - 2 if run >= 5 else 0
                run = 1
        score += 40 * (line.count("10111010000") + line.count("00001011101"))
    for y in range(size - 1):
        for x in range(size - 1):
            if m[y][x] == m[y][x + 1] == m[y + 1][x] == m[y + 1][x + 1]:
                score += 3
    dark = sum(map(sum, m))
    return score + 10 * ((abs(dark * 20 - size * size * 10) + size * size - 1) // (size * size) - 1)


def matrix(text):
    payload = text.encode()
    version = next((v for v, (room, _) in VERSIONS.items() if len(payload) + 2 <= room), None)
    if version is None:
        return None
    size = 17 + 4 * version
    m = [[False] * size for _ in range(size)]
    fixed = [[False] * size for _ in range(size)]  # the function modules: no data, no mask

    def put(x, y, dark):
        m[y][x], fixed[y][x] = dark, True
    for i in range(size):  # timing
        put(6, i, i % 2 == 0)
        put(i, 6, i % 2 == 0)
    for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):  # finders, with their separators
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                if 0 <= cx + dx < size and 0 <= cy + dy < size:
                    put(cx + dx, cy + dy, max(abs(dx), abs(dy)) not in (2, 4))
    if version > 1:  # (versions 2 to 6 have one alignment pattern)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                put(size - 7 + dx, size - 7 + dy, max(abs(dx), abs(dy)) != 1)

    def put_format(mask, to):
        data = 1 << 3 | mask  # level L
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = (data << 10 | rem) ^ 0x5412
        bit = [bool((bits >> i) & 1) for i in range(15)]
        where = [(8, i) for i in range(6)] + [(8, 7), (8, 8), (7, 8)] + [(14 - i, 8) for i in range(9, 15)]
        where2 = [(size - 1 - i, 8) for i in range(8)] + [(8, size - 15 + i) for i in range(8, 15)]
        for (x, y), (x2, y2), dark in zip(where, where2, bit):
            to[y][x] = to[y2][x2] = dark
            fixed[y][x] = fixed[y2][x2] = True
        to[size - 8][8], fixed[size - 8][8] = True, True  # (the module that is always dark)
    put_format(0, m)  # (reserves the format modules before the data goes in)
    words = _codewords(payload, version)
    i = 0
    for right in range(size - 1, 0, -2):  # the data, in column pairs from the right, up and down in turn
        right -= right <= 6  # (the timing column is skipped)
        for vert in range(size):
            for j in range(2):
                x = right - j
                y = size - 1 - vert if (right + 1) & 2 == 0 else vert
                if not fixed[y][x] and i < len(words) * 8:
                    m[y][x] = bool((words[i >> 3] >> (7 - (i & 7))) & 1)
                    i += 1
    best = None
    for k, mask in enumerate(MASKS):
        trial = [[m[y][x] ^ (not fixed[y][x] and mask(x, y)) for x in range(size)] for y in range(size)]
        put_format(k, trial)
        score = _penalty(trial)
        if best is None or score < best[0]:
            best = (score, trial)
    return best[1]


def terminal(text, quiet=2):
    """The code as lines of half blocks in black on white (true colour, so the terminal's theme doesn't invert it);
    [] if the text is too long for a code."""
    m = matrix(text)
    if m is None:
        return []
    size = len(m) + 2 * quiet
    full = [[False] * size for _ in range(quiet)] + [[False] * quiet + row + [False] * quiet for row in m]
    full += [[False] * size for _ in range(quiet + size % 2)]
    lines = []
    for y in range(0, len(full) - 1, 2):
        cells = "".join(" ▄▀█"[2 * full[y][x] + full[y + 1][x]] for x in range(size))
        lines.append(f"\x1b[38;2;0;0;0;48;2;255;255;255m{cells}\x1b[0m")
    return lines
