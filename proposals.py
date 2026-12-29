"""Prompt-local token and structured-text proposals. All pass through verification."""
import json
import re


class Copies:
    """One Python code point per token ID, with no decoding or normalization."""

    def __init__(self, prompt_length):
        self.prompt_length = prompt_length
        self.text = ""
        self.checked = {}

    def update(self, prefix):
        self.text += "".join(map(chr, prefix[len(self.text):]))

    def extend(self, draft):
        """Only extend an exact eight-ID context with an unambiguous continuation."""
        key = self.text[-5:] + "".join(map(chr, draft))
        end = len(self.text) - 4
        pos = self.text.find(key, 0, end)
        if pos < 0:
            return None
        start = pos + len(key)
        tail = self.text[start:start + 4]
        while (pos := self.text.find(key, pos + 1, end)) >= 0:
            start = pos + len(key)
            if self.text[start:start + 4] != tail:
                return None
        return tuple(map(ord, tail))

    def suggest(self, prefix, first=None):
        text = self.text
        key = text[-5:] if first is None else text[-5:] + chr(first)
        # All keys need a complete eight-token span, including the tail.
        end = len(text) - (8 - len(key))
        i = text.find(key, 0, end)
        if i < 0:
            return None
        tail = text[i + len(key):i + 8]
        # A repeated key only needs a scan of newly completed spans.
        start = self.checked.get(key)
        j = text.find(key, i + 1 if start is None else start, end)
        if j >= 0 or start is not None:
            while j >= 0:
                if text[j + len(key):j + 8] != tail:
                    self.checked[key] = j
                    return None
                j = text.find(key, j + 1, end)
            self.checked[key] = len(text) - 7
        elif i + 8 > self.prompt_length:
            return None
        elif first is None:
            # The original index uses only the final pair of each full span.
            if not all(any(text.find(x+y, 6) >= 0 and text.find(y+x, 6) >= 0
                           for x in key) for y in tail):
                return None
        return tuple(map(ord, tail))


class RollCopies(Copies):
    def __init__(self, prompt_length, piece, encode):
        super().__init__(prompt_length)
        self.piece = piece
        self.encode = encode

    def unique(self, key, width):
        """All complete occurrences in this prompt must have the same tail."""
        text = self.text
        end = self.prompt_length - width
        if end < len(key):
            return None
        i = text.find(key, 0, end)
        if i < 0:
            return None
        start = i + len(key)
        tail = text[start:start + width]
        i = text.find(key, i + 1, end)
        while i >= 0:
            if not text.startswith(tail, i + len(key)):
                return None
            i = text.find(key, i + 1, end)
        return tuple(map(ord, tail))

    def opening(self, prefix):
        tag = self.piece(prefix[-1])
        if tag.startswith(b'<') and tag[1:2].isalpha() and tag.endswith(b'>'):
            return self.unique(self.text[-1:], 3)

    def nested(self):
        # Match a line-opening tag with a variable value. Borrow the closing
        # bracket from the corresponding end tag and the next child delimiter
        # from the example, even if the example fused its value with '>'.
        prompt = self.text[:self.prompt_length]
        head = self.text[-5:-1]
        i = prompt.find(head)
        if i < 0:
            return None
        child = prompt.find(head[1:3], i + len(head), i + 16)
        if child < 0 or not self.piece(ord(prompt[child-1])).endswith(b'>'):
            return None
        k = prompt.find(head[-1], child, len(prompt)-1)
        while k >= 0:
            if self.piece(ord(prompt[k-1])) == b'</' and self.piece(ord(prompt[k+1])) == b'>':
                return tuple(map(ord, prompt[k+1] + prompt[child:child+2]))
            k = prompt.find(head[-1], k+1, len(prompt)-1)

    def suggest(self, prefix, first=None):
        base = super().suggest(prefix, first)
        if base:
            return base
        last = self.piece(prefix[-1])
        if last.isdigit() and (first is None or self.piece(first).isdigit()):
            key = self.text[-4:] + ('' if first is None else chr(first))
            tail = self.unique(key, 3 if first is None else 2)
            if tail and all(self.piece(t).isdigit() for t in tail):
                return tail
        if first is None and len(prefix) >= 5:
            if self.piece(prefix[-2]) == b'</':
                return self.unique(self.text[-3:], 3)
            if last.startswith(b'=') and last[1:].isalpha() and self.piece(prefix[-3]) == b'<':
                return self.nested()


class LeapCopies(RollCopies):
    field = re.compile(rb'"([A-Za-z_]\w*)"\s*:\s*(\d+(?:\.\d+)?(?=\s*[,}\]]|$))?')
    label = re.compile(rb'\b([A-Za-z_]\w*)["*` ]*[:|] *`?(\d*\.?\d*)$')
    numbers = None

    def index_numbers(self, prefix):
        # Map byte offsets back to the original token IDs. A name also used
        # for an object, a string or a differently tokenized value is unsafe.
        data, offsets = bytearray(), {}
        for i in range(self.prompt_length):
            offsets[len(data)] = i
            data.extend(self.piece(prefix[i]) or b'\0')
        offsets[len(data)] = self.prompt_length
        fields = {}
        for match in self.field.finditer(data):
            a, b = match.span(2)
            i, j = offsets.get(a), offsets.get(b)
            values = fields.setdefault(match[1], set())
            if i is None or j is None or j-i != b-a:
                values.add(())
            else:
                values.add(tuple(prefix[i:j]))
        return fields

    def number(self, prefix, first):
        text = b''.join(map(self.piece, prefix[-24:]))
        match = self.label.search(text if first is None else text + self.piece(first))
        if not match or (match.start() == 0 and len(prefix) > 24):
            return
        if self.numbers is None:
            self.numbers = self.index_numbers(prefix)
        values = self.numbers.get(match[1])
        if not values or () in values:
            return
        # Only copy an agreed continuation, including when formats differ
        # between the source field and a quoted label or a table cell.
        n, width = len(match[2]), 3 if first is None else 2
        tails = {v[n:n+width] for v in values if b''.join(map(self.piece, v[:n])) == match[2]}
        if len(tails) == 1:
            tail = tails.pop()
            if len(tail) == width:
                return tail

    def suggest(self, prefix, first=None):
        base = super().suggest(prefix, first)
        if base:
            return base
        last = self.piece(prefix[-1])
        part = last if first is None else self.piece(first)
        if part.isdigit() or part in (b' ', b'.') or part.endswith(b'`'):
            return self.number(prefix, first)
        if len(prefix) < 6 or len(prefix) < self.prompt_length + 3:
            return
        if first is None:
            if last in (b'<', b'</') and self.piece(prefix[-2]) == b'\n' and self.piece(prefix[-5]) != b'</':
                return self.unique(self.text[-3:], 3)
            return
        # A split attribute or a dotted value can finish a line. Reuse only
        # delimiters seen around the same closing tag in the prompt.
        if last == b'=' and part.isalpha() and self.piece(prefix[-3]) == b'<':
            tag, start = self.text[-2], 1
        elif part.startswith(b'=') and part[1:].isalpha() and self.piece(prefix[-2]) == b'<':
            tag, start = self.text[-1], 1
        elif (part.startswith(b'.') and part[1:].isalnum() and self.piece(prefix[-2]) == b'\n'
              and self.piece(prefix[-3]) == b'>' and self.piece(prefix[-6]) == b'<'):
            tag, start = self.text[-5], -2
        else:
            return
        if self.prompt_length < 5:
            return None
        i = self.text.find(tag, 2, self.prompt_length-2)
        while i >= 0:
            if (self.piece(prefix[i-1]) == b'</' and self.piece(prefix[i+1]) == b'>'
                    and self.piece(prefix[i-2]) == self.piece(prefix[i+2]) == b'\n'):
                return tuple(prefix[i+start:i+start+2])
            i = self.text.find(tag, i+1, self.prompt_length-2)


class EchoCopies(LeapCopies):
    header = re.compile(rb"<(\w+)=(\w+)>\n")
    signatures = re.compile(rb'"name"\s*:\s*"(\w+)".*?"required"\s*:\s*\[([^\]]+)\]')
    file = re.compile(rb"(?<![\w./])([A-Za-z_]\w*)(\.[a-zA-Z]\w*)\b")
    source = None
    output = b""

    def update(self, prefix):
        start = max(len(self.text), self.prompt_length)
        super().update(prefix)
        self.output += b"".join(map(self.piece, prefix[start:]))

    def context(self, p):
        if self.source is None:
            self.source = b"".join(map(self.piece, p[: self.prompt_length]))
        return self.source

    def xml(self, p, out):
        if not (out.endswith((b"<", b"=", b"\n")) or out[-1:].isalpha()):
            return
        src = self.context(p)
        tags = self.header.findall(out)
        if not tags and out.endswith(b"="):
            names = {k for k, _ in self.signatures.findall(src)}
            unused = names - {v for _, v in self.header.findall(src)}
            if len(unused) == 1 and len(names) > 1:
                name = unused.pop()
                if b" " + name + b" " in src:
                    return name + b">\n"
        if not tags:
            return
        fn = tags[0][1]
        schema = dict(self.signatures.findall(src)).get(fn)
        if not schema:
            return
        pending = [x for x in re.findall(rb'"(\w+)"', schema) if x not in {v for _, v in tags[1:]}]
        if pending:
            if len(tags) == 1 and re.search(rb">\n<\w+$", out):
                return b"=" + pending[0] + b">\n"
            if len(tags) > 1 and out.endswith(b"\n<"):
                return tags[-1][0] + b"=" + pending[0] + b">"
        if len(tags) == 2:
            value = out.rsplit(b"\n", 1)[1]
            files = set(self.file.findall(src))
            if value.isalpha():
                ext = {ext for stem, ext in files if stem == value}
                if len(ext) == 1:
                    return ext.pop() + b"\n</"
            elif not value and out.endswith(b">\n"):
                files = {(a, b) for a, b in files if b"\n" + a + b + b"\n</" not in src}
                prior = re.findall(rb"\n(\w+)(\.\w+)\n</" + tags[-1][0] + b">", src)
                if prior and len(files) != 1:
                    files = {(a, b) for a, b in files if b == prior[-1][1]}
                if len(files) == 1:
                    stem, ext = files.pop()
                    return stem + ext + b"\n"
        if len(tags) > 1 and not pending and out.endswith(b"</" + tags[-1][0] + b">\n"):
            return b"</" + tags[0][0] + b">"

    def values(self, p, out):
        m = re.search(rb'\b([A-Za-z_]\w*)[`*"]*([:|]| \|)([ `]*)(\d*\.?\d*)$', out)
        if not m:
            return
        key, sep, pad, done = m.groups()
        if b"|" in sep and (not done or len(out.splitlines()[-1].split(b"|")) > 3):
            return
        src = self.context(p)
        vals = set(re.findall(rb'"' + key + rb'"\s*:\s*(\d+(?:\.\d+)?)', src))
        if not vals:
            return
        if len(vals) > 1:
            groups = re.findall(rb'"(\w+)"\s*:\s*\{([^{}]+)\}', src)
            scope = [
                (out.rfind(k), v) for k, v in groups if out.rfind(k) >= 0 and b'"' + key + b'"' in v
            ]
            if scope:
                vals = set(re.findall(rb'"' + key + rb'"\s*:\s*(\d+(?:\.\d+)?)', max(scope)[1]))
        if not done and not pad:
            seen = re.findall(re.escape(sep) + rb"( [`]?)(?=\d)", out)
            pad = seen[-1] if seen else b" "
            local = out.rsplit(b"\n\n", 1)[-1]
            if sep == b":" and re.search(rb": \*\*\d[^\n]*\n[^\n]*:$", local):
                pad = b" **"
        else:
            pad = b""
        tails = {pad + v[len(done) : len(done) + 3] for v in vals if v.startswith(done)}
        if len(tails) == 1:
            return tails.pop()

    def structured(self, p, out):
        # Join flattened JSON names to the corresponding nested scalar.
        last = out.rsplit(b"\n", 1)[-1]
        pair = re.fullmatch(rb' +"(\w+)_(\w+)', last)
        if pair:
            group, field = pair.groups()
            src = self.context(p)
            bodies = re.findall(rb'"' + group + rb'"\s*:\s*\{([^{}]+)\}', src)
            vals = {
                v
                for body in bodies
                for v in re.findall(rb'"' + field + rb'"\s*:\s*(true|false|null)', body)
            }
            if len(vals) == 1 and b'": ' in out:
                return self.take(b'": ' + vals.pop() + b",", 3)
        if out.endswith((b"}\n", b"]\n")):
            tags = self.header.findall(out)
            if len(tags) >= 2 and b"</" + tags[-1][0] + b">" in out:
                return self.take(b"</" + tags[-1][0] + b">", 3)
        if out.endswith(b",\n") and b"\n{" in out:
            # Copy the next identifier in the line defining these JSON fields.
            keys = re.findall(rb'\n( +")([A-Za-z_]\w*)":', out)
            if not keys:
                return
            src = self.context(p)
            for line in reversed(src.splitlines()):
                if b'"' in line or keys[0][1] not in line:
                    continue
                names = re.findall(rb"\b[A-Za-z][a-zA-Z0-9]*_\w+\b", line)
                if len(names) >= len(keys) and names[: len(keys) - 1] == [k for _, k in keys[1:]]:
                    return self.take(keys[0][0] + names[len(keys) - 1], 3)
        if out.endswith(b"\n- `") or re.search(rb"\n- `?[a-zA-Z_]+$", out):
            # Reuse an earlier run of the same list structure.
            text = self.text[self.prompt_length :]
            start = text.rfind(text[-5:], 0, len(text) - 3)
            if start >= 0:
                tail = tuple(map(ord, text[start + 5 : start + 8]))
                parts = [self.piece(t) for t in tail]
                if len(parts) == 3 and all(not part.isalnum() and b"|" not in part for part in parts):
                    return tail

    def opening(self, p):
        base = super().opening(p)
        if base or not self.piece(p[-1]).isdigit():
            return base
        return self.numeric(p, self.piece(p[-1]), 3)

    def numeric(self, p, out, width):
        src = self.context(p)
        arrays = re.findall(rb'\[\s*((?:"\d+"\s*,\s*)+"\d+")\s*\]', src)
        if arrays and not re.search(rb"\d+, +\d+", src[src.rfind(arrays[-1]) :]):
            line = b", ".join(re.findall(rb"\d+", arrays[-1]))
            if line.startswith(out):
                return self.take(line[len(out) :], width)
        if len(out) >= 2 or not arrays:
            matches = re.findall(rb"\b" + re.escape(out) + rb"\d+(?:\.\d+)?", src[-512:])
            if len(set(matches)) == 1:
                tail = matches[-1][len(out) :]
                return self.take(tail, width)

    def take(self, raw, width):
        if raw:
            seq = self.encode(raw)
            if len(seq) >= width:
                return seq[:width]

    def suggest(self, p, first=None):
        base = super().suggest(p, first)
        if base:
            return base
        width = 3 if first is None else 2
        out = self.output
        if first is not None:
            out += self.piece(first)
        if first is None and out.startswith(b"<"):
            tail = self.take(self.xml(p, out), width)
            if tail:
                return tail
        if first is None:
            tail = self.structured(p, out)
            if tail:
                return tail
        if re.fullmatch(rb"[\d,. ]+", out):
            return self.numeric(p, out, width)
        if out.endswith((b" ", b"`", b":", b"|", b".")) or out[-1:].isdigit():
            return self.take(self.values(p, out), width)


class ScribeCopies(EchoCopies):
    prepared = False
    data = None
    query = b""
    names = ()
    xml_plan = b""
    literal = re.compile(rb"\b(?:true|false|null|\d+(?:\.\d+)?)\b")

    def prepare(self, p):
        if self.prepared:
            return
        self.prepared = True
        before, sep, block = self.context(p).rpartition(b"\n{")
        if not sep:
            return
        try:
            obj, _ = json.JSONDecoder(parse_float=str, parse_int=str).raw_decode(
                "{" + block.decode("utf8", "replace")
            )
        except (ValueError, RecursionError):
            return
        self.data = {k.encode(): v for k, v in obj.items() if k.isascii()}
        for line in reversed(before.splitlines()):
            if line.startswith((b"<", b"{", b" ")) or b'"' in line:
                continue
            keys = list(dict.fromkeys(re.findall(rb"\b[A-Za-z_]\w*", line)))
            if self.data.keys() & set(keys):
                self.query, self.names = line, keys
                break

    @staticmethod
    def scalar(v):
        if isinstance(v, str) and re.fullmatch(r"-?\d+(?:\.\d+)?", v):
            return v.encode()
        if isinstance(v, bool) or v is None:
            return json.dumps(v).encode()

    def projection(self):
        fields = {}
        for key in self.names:
            if key in self.data:
                val = self.scalar(self.data[key])
            elif b"_" in key:
                group, _, leaf = key.rpartition(b"_")
                body = self.data.get(group)
                if isinstance(body, dict) and leaf.decode() in body:
                    val = self.scalar(body[leaf.decode()])
                else:
                    values = self.literal.findall(self.query.partition(key)[2])
                    val = values[0] if len(set(values)) == 1 else None
            else:
                continue
            if val:
                fields[key] = val
        if len(fields) >= 2:
            return b"{\n" + b",\n".join(b'  "' + k + b'": ' + v for k, v in fields.items()) + b"\n}"

    def replacement(self, keys):
        matches = [k for k in self.names if k in self.data]
        vals = self.literal.findall(self.query)
        if len(matches) == 1 and len(keys) == 2 and vals:
            k = matches[0]
            old = self.scalar(self.data[k])
            new = set(vals) - {old}
            if old and len(new) == 1:
                stem = '"' + k.decode() + '": '
                values = (stem + old.decode(), stem + new.pop().decode())
                return json.dumps([dict(zip(keys, values))]).encode()

    def xml_body(self, p, out):
        if self.xml_plan:
            if self.xml_plan.startswith(out):
                return self.xml_plan[len(out) :]
            return
        tags = self.header.findall(out)
        if len(tags) < 2:
            return
        tag = tags[1][0]
        if len(tags) == 2 and out.endswith(b">\n"):
            earlier = re.findall(b"<" + tag + b"=" + tags[1][1] + rb">\n([^\n<>]+)\n</", self.context(p))
            if earlier and earlier[-1] in self.query:
                return earlier[-1] + b"\n"
        head = b"<" + tag + b"="
        left, sep, partial = out.rpartition(head)
        if not sep or b"\n" in partial:
            return
        for line in self.context(p).splitlines():
            if not line.startswith(b"{") or tags[0][1] not in line:
                continue
            try:
                fn = json.loads(line)["function"]
                if fn["name"].encode() != tags[0][1]:
                    continue
                spec = fn["parameters"]
                key = spec["required"][-1]
                item = spec["properties"][key]
                if not (key.encode() + b">").startswith(partial):
                    continue
                if item["type"] == "array":
                    body = self.replacement(item["items"]["required"])
                elif item["type"] == "string":
                    body = self.projection()
                else:
                    continue
            except (KeyError, TypeError, ValueError, IndexError, AttributeError, RecursionError):
                continue
            if body:
                self.xml_plan = left + head + key.encode() + b">\n" + body + b"\n</" + tag + b">"
                return self.xml_plan[len(out) :]

    def table(self, out):
        lines = out.rsplit(b"\n\n", 1)[-1].split(b"\n")
        if not lines[0].startswith(b"|"):
            return
        if len(lines) == 1:
            header = lines[0].split(b"|")
            # Complete an unambiguous compound column shared by the groups.
            if len(header) > 3 and header[-1].strip():
                fields = [h.strip().decode("ascii", "ignore") for h in header[2:]]
                known, stem = fields[:-1], fields[-1]
                if not stem or not all(known):
                    return
                keys = {
                    k
                    for name in self.names
                    if isinstance(obj := self.data.get(name), dict) and all(c in obj for c in known)
                    for k in obj
                    if k.startswith(stem + "_")
                }
                if len(keys) == 1:
                    return keys.pop()[len(stem) :].encode() + b" |\n"
            if len(header) == 4 and lines[0].endswith(b" |") and not header[2].isascii():
                width = sum(1 if c.isascii() else 2 for c in header[1].decode("utf8", "replace"))
                return b"\n|" + b"-" * width
            return
        cols = [c.strip() for c in lines[0].strip(b"|").split(b"|")]
        if len(lines) == 2:

            def span(c):
                return sum(1 if ch.isascii() else 2 for ch in c.decode("utf8", "replace"))

            rule = b"|" + b"".join(b"-" * (span(c) + 2) + b"|" for c in cols) + b"\n|"
            if lines[1].count(b"|") >= 2 and rule.startswith(lines[1]):
                return rule[len(lines[1]) :]
            return
        if not re.fullmatch(rb"\|[-|]+\|", lines[1]):
            return
        m = re.match(rb"\| (\*\*|`)", lines[2])
        if not m:
            return
        marker = m[1]
        rows = []
        for name in self.names:
            if name not in self.data:
                continue
            obj = self.data[name]
            if len(cols) == 2:
                val = self.scalar(obj)
                if not val:
                    continue
                vals = [marker + val + marker if marker == b"`" else val]
            elif isinstance(obj, dict) and all(c.decode("ascii", "ignore") in obj for c in cols[1:]):
                vals = []
                for c in cols[1:]:
                    v = obj[c.decode("ascii", "ignore")]
                    val = self.scalar(v)
                    if not val:
                        return
                    vals.append(b"`" + val + b"`" if isinstance(v, bool) else val)
            else:
                continue
            rows.append(b"| " + marker + name + marker + b" | " + b" | ".join(vals) + b" |")
        seen = b"\n".join(lines[2:])
        plan = b"\n".join(rows)
        if marker == b"`" and seen[-1:].isdigit():
            return
        if plan.startswith(seen):
            return plan[len(seen) :]

    def opening(self, p):
        base = super().opening(p)
        if base or not re.fullmatch(rb"#{1,6}", self.output):
            return base
        # A Markdown heading can identify the one file just supplied.
        self.prepare(p)
        files = set(self.file.findall(self.query))
        if len(files) == 1:
            name = b"".join(files.pop())
            if b"\n" + name + b"\n</" in self.context(p):
                return self.take(b" " + name + b" ", 3)

    def bullets(self, out):
        section = out.rsplit(b"\n\n", 1)[-1]
        lines = section.split(b"\n")
        last = lines[-1]
        groups = [k for k in self.names if isinstance(self.data.get(k), dict)]
        # A scalar list commonly follows the order of the requested names.
        scalar = [k for k in self.names if k in self.data and self.scalar(self.data[k])]
        if scalar and b"\n- `" in section:
            m = re.search(rb"\n- `(\w+)`: (\*\*|`)?\d", section)
            if m and m[1] == scalar[0]:
                emphasis = m[2] or b""
                plan = b"\n".join(
                    b"- `" + k + b"`: " + emphasis + self.scalar(self.data[k]) + emphasis for k in scalar
                )
                seen = section[section.index(b"\n- `") + 1 :]
                if plan.startswith(seen):
                    return plan[len(seen) :]

        # Repeat the column order and delimiters of a preceding sibling.
        siblings = [k for k in groups if b"**" + k in out]
        if siblings and not section and len(siblings) < len(groups):
            prev = b"**" + siblings[-1]
            if b"\n" + prev + b" " in out:
                return b"**" + groups[len(siblings)] + b" "
        if len(siblings) > 1 and section.startswith(b"**" + siblings[-1]):
            prev = b"**" + siblings[-2]
            old = out.partition(prev)[2].partition(b"\n\n")[0]
            rows = old.split(b"\n")
            if len(lines) < len(rows):
                row = rows[len(lines) - 1]
                key = re.match(rb"- `?(\w+)", row)
                if key:
                    field = key[1].decode()
                    now = self.data[siblings[-1]]
                    if field in now:
                        value = self.scalar(now[field])
                        if value:
                            row = re.sub(
                                rb"(: [`*]*)(true|false|null|\d+(?:\.\d+)?)",
                                lambda m: m[1] + value,
                                row,
                                count=1,
                            )
                if len(lines) == 1:
                    row = b"**" + siblings[-1] + row
                if row.startswith(last):
                    return row[len(last) :] + b"\n" + rows[len(lines)].split(b":")[0] + b":"
            elif len(lines) == len(rows) and not last:
                return rows[-1].partition(b":")[0] + b":"

        # Infer an unfinished member from an unambiguous prefix and the
        # punctuation already established in this list.
        active = [k for k in groups if b"`" + k + b"`" in out or b"**" + k in out]
        if not active:
            return
        obj = self.data[active[-1]]
        m = re.fullmatch(rb"- `(\w+)(?:`: `([\d.]*))?", last)
        if m and b"`: `" in section:
            keys = [k for k in obj if k.isascii() and k.encode().startswith(m[1])]
            if len(keys) == 1:
                k = keys[0]
                val = self.scalar(obj[k])
                if val:
                    plan = b"- `" + k.encode() + b"`: `" + val + b"`"
                    if plan.startswith(last) and not last[-1:].isdigit():
                        return plan[len(last) :]
        if (
            re.fullmatch(rb"- `\w+`: `[\d.]+`", last)
            and len(siblings) == 1
            and not re.search(rb"`: `\d", section[: -len(last)])
        ):
            return b"\n- `"
        m = re.search(rb"(?:^ *- |[^\w ])(\w+)( = ?[\d.]*)?$", last)
        if m and (m[2] or re.match(rb"^ *- \w+$", last)):
            keys = [k for k in obj if k.isascii() and k.encode().startswith(m[1])]
            if len(keys) == 1:
                k = keys[0]
                val = self.scalar(obj[k])
                if val and (m[2] or k.encode() != m[1]):
                    sep = b" = " if m[2] or last.startswith(b"  -") else b": "
                    plan = k.encode() + sep + val
                    seen = last[m.start(1) :]
                    if plan.startswith(seen):
                        return plan[len(seen) :]

    def extra(self, p):
        out = self.output
        if not out.startswith(b"<") and b"|" not in out and b"\n-" not in out:
            return
        self.prepare(p)
        if not self.names:
            return
        if out.startswith(b"<"):
            return self.xml_body(p, out)
        if b"|" in out:
            return self.table(out)
        return self.bullets(out)

    def suggest(self, p, first=None):
        base = super().suggest(p, first)
        if base or first is not None:
            return base
        tail = self.extra(p)
        if tail:
            fragment = re.match(rb"[\x00-\x7f]+", tail[:40])
            if fragment:
                return self.take(fragment[0], 3)
