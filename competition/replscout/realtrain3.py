"""A third set of training tasks on real packages (realtrain3_requirements.txt), disjoint from realpkg.py,
realtrain.py and realtrain2.py. For the third correction round (v11): the model trained on rounds one and two
is run on these, and dagger.py turns where it still goes wrong into rows."""

from __future__ import annotations

import random

WORDS = ["harbor", "lantern", "meadow", "quartz", "saffron", "thimble", "walnut", "zephyr", "orchid", "pebble", "ribbon", "cobalt"]
IMAGE = "replscout-realtrain3:1"


def _ints(rng, low, high, a=1, b=60):
    return [rng.randint(a, b) for _ in range(rng.randint(low, high))]


def lark_sum(rng):
    xs = _ints(rng, 3, 6, 1, 99)
    text = " + ".join(map(str, xs[:-1])) + f" * {xs[-1]}"
    grammar = 'start: sum\n?sum: product | sum "+" product -> add\n?product: NUMBER | product "*" NUMBER -> mul\n%import common.NUMBER\n%import common.WS\n%ignore WS'
    return "lark", f"parse the arithmetic text \"{text}\" with a grammar (multiplication binds tighter than addition) using the package's LALR parser, evaluate the tree, and report the value", f"_p = lark.Lark({grammar!r}, parser='lalr')\n_t = _p.parse({text!r})\ndef _ev(n):\n    if isinstance(n, lark.Token):\n        return int(n)\n    if n.data == 'start':\n        return _ev(n.children[0])\n    a, b = _ev(n.children[0]), _ev(n.children[1])\n    return a + b if n.data == 'add' else a * b", "_ev(_t)", ["Lark", "Token", "Tree"]


def lark_count(rng):
    ws = [rng.choice(WORDS) for _ in range(rng.randint(3, 6))]
    text = "(" + " ".join(ws[:2]) + " (" + " ".join(ws[2:]) + "))"
    grammar = "?start: list\nlist: \"(\" item* \")\"\n?item: list | WORD\n%import common.WORD\n%import common.WS\n%ignore WS"
    return "lark", f"parse the nested list text \"{text}\" with a grammar for parenthesised lists of words, and report the number of list nodes in the parse tree multiplied by 100, plus the number of word tokens", f"_t = lark.Lark({grammar!r}).parse({text!r})", "sum(1 for _ in _t.find_data('list')) * 100 + len(list(_t.scan_values(lambda v: isinstance(v, lark.Token))))", ["Lark", "Tree.find_data", "Tree.scan_values"]


def parsimonious_kv(rng):
    pairs = [(rng.choice(WORDS), rng.randint(1, 99)) for _ in range(rng.randint(3, 5))]
    text = ";".join(f"{k}={v}" for k, v in pairs)
    grammar = 'pairs = pair (";" pair)*\npair = key "=" num\nkey = ~"[a-z]+"\nnum = ~"[0-9]+"'
    return "parsimonious", f"parse the text \"{text}\" with a PEG grammar for ';'-separated key=number pairs (not with split or regular expressions on the whole text) and report the sum of the numbers multiplied by 10, plus the number of pairs", f"_g = parsimonious.Grammar({grammar!r})\n_t = _g.parse({text!r})\n_nums = []\ndef _walk(n):\n    if n.expr_name == 'num':\n        _nums.append(int(n.text))\n    for c in n.children:\n        _walk(c)\n_walk(_t)", "sum(_nums) * 10 + len(_nums)", ["Grammar", "Grammar.parse"]


def regex_fuzzy(rng):
    target = rng.choice(WORDS)
    words = rng.sample(WORDS, 6)
    variants = [w[:2] + "x" + w[3:] if i % 2 == 0 else w for i, w in enumerate(words)]
    text = " ".join(variants + [target[:-1] + "q"])
    return "regex", f"in the text \"{text}\", count the whole words that match \"{target}\" with at most one substitution (fuzzy matching), using the package's fuzzy-matching syntax", "", f"len(regex.findall(r'\\b(?:{target}){{s<=1}}\\b', {text!r}))", ["findall"]


def regex_props(rng):
    text = rng.choice(["Ölçü 12 kg, ağırlık 7", "Çiçek 3 adet ve ǅungla 9", "Straße 4 und Ärger 15", "ΑΒΓ alpha 6 beta 22"]) + " " + rng.choice(WORDS).title()
    return "regex", f"in the text \"{text}\", count the uppercase letters using the Unicode property for uppercase letters, multiply by 100, and add the number of runs of decimal digits", "", f"len(regex.findall(r'\\p{{Lu}}', {text!r})) * 100 + len(regex.findall(r'\\p{{Nd}}+', {text!r}))", ["findall"]


def babel_currency(rng):
    amount = round(rng.uniform(1000, 99999), 2)
    loc = rng.choice(["de_DE", "fr_FR", "en_US", "tr_TR", "ja_JP"])
    cur = rng.choice(["EUR", "USD", "TRY", "JPY"])
    return "babel", f"format {amount} as a currency amount in {cur} for the locale {loc} and report the number of characters of the result multiplied by 100, plus the number of digits in it", f"import babel.numbers\n_t = babel.numbers.format_currency({amount}, '{cur}', locale='{loc}')", "len(_t) * 100 + sum(ch.isdigit() for ch in _t)", ["numbers.format_currency"]


def babel_dates(rng):
    y, m, d = 2025, rng.randint(1, 12), rng.randint(1, 28)
    loc = rng.choice(["de_DE", "fr_FR", "es_ES", "tr_TR", "it_IT"])
    return "babel", f"format the date {y}-{m:02d}-{d:02d} in the 'full' date format of the locale {loc} and report the number of characters of the result", f"import datetime\nimport babel.dates\n_t = babel.dates.format_date(datetime.date({y}, {m}, {d}), format='full', locale='{loc}')", "len(_t)", ["dates.format_date"]


def phonenumbers_parse(rng):
    nums = [("+90 212 555 01 2" + str(rng.randint(0, 9)), None), ("(415) 555-01" + str(rng.randint(10, 99)), "US"), ("030 1234567" + str(rng.randint(0, 9)), "DE")]
    text, region = rng.choice(nums)
    return "phonenumbers", f"parse the phone number \"{text}\"" + (f" as a number from the region {region}" if region else "") + ", and report its country calling code multiplied by 100000, plus the number of digits of its national number, multiplied by 10, plus 1 if the number is possible (0 otherwise)", f"_n = phonenumbers.parse({text!r}, {region!r})", "_n.country_code * 100000 + len(str(_n.national_number)) * 10 + int(phonenumbers.is_possible_number(_n))", ["parse", "is_possible_number"]


def phonenumbers_format(rng):
    text = rng.choice(["+44 20 7946 09", "+33 1 23 45 67 8", "+81 3 1234 567", "+49 30 123456"]) + str(rng.randint(10, 99))
    return "phonenumbers", f"parse the phone number \"{text}\" and format it in the E.164 format and in the INTERNATIONAL format; report the length of the first multiplied by 100, plus the number of spaces in the second", f"_n = phonenumbers.parse({text!r}, None)\n_a = phonenumbers.format_number(_n, phonenumbers.PhoneNumberFormat.E164)\n_b = phonenumbers.format_number(_n, phonenumbers.PhoneNumberFormat.INTERNATIONAL)", "len(_a) * 100 + _b.count(' ')", ["parse", "format_number", "PhoneNumberFormat"]


def validators_check(rng):
    items = [rng.choice(["user@example.com", "bad@", "a.b@c.org", "x@y"]), rng.choice(["https://example.com/a?b=1", "htp:/broken", "http://localhost:8000", "ftp://files.example.org"]), rng.choice(["192.168.1.300", "10.0.0.1", "255.255.255.255", "1.2.3"])]
    return "validators", f"check whether \"{items[0]}\" is a valid email address, \"{items[1]}\" is a valid URL and \"{items[2]}\" is a valid IPv4 address with the package's validators (a failed check returns a falsy failure object, not an exception), and report the three results as a three-digit number of ones and zeros, in that order", "", f"int(''.join('1' if f else '0' for f in (validators.email({items[0]!r}), validators.url({items[1]!r}), validators.ipv4({items[2]!r}))))", ["email", "url", "ipv4"]


def netaddr_cidr(rng):
    a, b = rng.randint(1, 223), rng.randint(0, 255)
    prefix = rng.randint(20, 28)
    return "netaddr", f"take the network {a}.{b}.0.0/{prefix}, split it into subnets of prefix length {prefix + 2}, and report the number of subnets multiplied by 10000, plus the number of addresses in one subnet", f"_n = netaddr.IPNetwork('{a}.{b}.0.0/{prefix}')\n_s = list(_n.subnet({prefix + 2}))", "len(_s) * 10000 + _s[0].size", ["IPNetwork", "IPNetwork.subnet"]


def netaddr_merge(rng):
    base = rng.randint(1, 200)
    nets = [f"10.{base}.{i}.0/24" for i in rng.sample(range(0, 8), 5)]
    return "netaddr", f"merge the networks {nets} into the smallest list of CIDR blocks that covers exactly the same addresses, and report the number of blocks multiplied by 100, plus the smallest prefix length among them", f"_m = netaddr.cidr_merge({nets})", "len(_m) * 100 + min(n.prefixlen for n in _m)", ["cidr_merge"]


def shortuuid_encode(rng):
    n = rng.randint(10**6, 10**12)
    alphabet = "".join(rng.sample("abcdefghjkmnpqrstuvwxyz23456789", 16))
    return "shortuuid", f"encode the integer {n} (as a UUID with that integer value) with a short-UUID encoder that uses the alphabet \"{alphabet}\", and report the sum of the character codes (ord) of the result", f"import uuid\n_s = shortuuid.ShortUUID(alphabet={alphabet!r})\n_t = _s.encode(uuid.UUID(int={n}))", "sum(ord(c) for c in _t)", ["ShortUUID", "ShortUUID.encode"]


def xxhash_digest(rng):
    w = " ".join(rng.sample(WORDS, 3))
    seed = rng.randint(0, 999)
    return "xxhash", f"compute the 32-bit xxHash of the text \"{w}\" (UTF-8 bytes) with the seed {seed}, and report it modulo 1000003", "", f"xxhash.xxh32({w!r}.encode(), seed={seed}).intdigest() % 1000003", ["xxh32"]


def mmh3_hash(rng):
    ws = rng.sample(WORDS, 3)
    seed = rng.randint(0, 99)
    return "mmh3", f"compute the signed 32-bit MurmurHash3 of each of the words {ws} with the seed {seed}, and report the sum of the absolute values modulo 1000003", "", f"sum(abs(mmh3.hash(w, {seed})) for w in {ws}) % 1000003", ["hash"]


def toposort_layers(rng):
    nodes = list(range(1, 9))
    deps = {n: set(rng.sample([m for m in nodes if m < n], k=min(rng.randint(0, 2), n - 1))) for n in nodes}
    return "toposort", f"given the dependencies {deps} (each key depends on the numbers in its set), group the items into layers in which every item depends only on items of earlier layers, and report the number of layers multiplied by 100, plus the size of the largest layer", f"_l = list(toposort.toposort({deps}))", "len(_l) * 100 + max(len(x) for x in _l)", ["toposort"]


def frozendict_ops(rng):
    data = {w: rng.randint(1, 50) for w in rng.sample(WORDS, 4)}
    k = rng.choice(list(data))
    v = rng.randint(51, 99)
    return "frozendict", f"make an immutable dictionary from {data}, derive from it (with the package's own method, not by copying into a dict) a new one in which \"{k}\" is {v}, and report the sum of the values of the original multiplied by 1000, plus the sum of the values of the new one", f"_a = frozendict.frozendict({data})\n_b = _a.set({k!r}, {v})", "sum(_a.values()) * 1000 + sum(_b.values())", ["frozendict", "frozendict.set"]


def cattrs_structure(rng):
    rows = [{"name": rng.choice(WORDS), "qty": str(rng.randint(1, 99))} for _ in range(rng.randint(3, 5))]
    return "cattrs", f"define an attrs class Item with fields name (str) and qty (int), turn the raw records {rows} into a list of Item with the package's structuring (so that qty is converted to int), and report the sum of the qty values multiplied by 10, plus the number of items", f"import attrs\n@attrs.define\nclass Item:\n    name: str\n    qty: int\n_items = cattrs.structure({rows}, list[Item])", "sum(i.qty for i in _items) * 10 + len(_items)", ["structure"]


def dacite_from(rng):
    data = {"name": rng.choice(WORDS), "size": {"w": rng.randint(1, 50), "h": rng.randint(1, 50)}, "tags": rng.sample(WORDS, 2)}
    return "dacite", f"define dataclasses Size(w: int, h: int) and Box(name: str, size: Size, tags: list[str]), build a Box from the nested data {data} with the package (nested dataclasses included), and report box.size.w * box.size.h plus the total length of the tags", f"import dataclasses\n@dataclasses.dataclass\nclass Size:\n    w: int\n    h: int\n@dataclasses.dataclass\nclass Box:\n    name: str\n    size: Size\n    tags: list[str]\n_b = dacite.from_dict(data_class=Box, data={data})", "_b.size.w * _b.size.h + sum(len(t) for t in _b.tags)", ["from_dict"]


def marshmallow_errors(rng):
    rows = [{"name": rng.choice([rng.choice(WORDS), ""]), "age": rng.choice([rng.randint(1, 99), -3, "x"])} for _ in range(rng.randint(4, 6))]
    return "marshmallow", f"validate the records {rows} with a schema whose 'name' is a required string of length at least 1 and whose 'age' is a required integer of at least 0, and report the number of records with errors multiplied by 100, plus the total number of fields with errors", "class _S(marshmallow.Schema):\n    name = marshmallow.fields.String(required=True, validate=marshmallow.validate.Length(min=1))\n    age = marshmallow.fields.Integer(required=True, validate=marshmallow.validate.Range(min=0))\n_e = [_S().validate(r) for r in " + repr(rows) + "]", "sum(1 for e in _e if e) * 100 + sum(len(e) for e in _e)", ["Schema", "fields.String", "fields.Integer", "validate.Length", "validate.Range", "Schema.validate"]


def jinja_render(rng):
    items = [{"name": rng.choice(WORDS), "qty": rng.randint(1, 20)} for _ in range(rng.randint(3, 5))]
    k = rng.randint(3, 12)
    template = "{% for i in items if i.qty > " + str(k) + " %}{{ i.name|upper }}:{{ i.qty }};{% endfor %}"
    return "jinja2", f"render the template {template!r} with items={items}, and report the length of the result multiplied by 10, plus the number of ';' in it", f"_t = jinja2.Environment().from_string({template!r}).render(items={items})", "len(_t) * 10 + _t.count(';')", ["Environment", "Environment.from_string"]


def chevron_render(rng):
    data = {"title": rng.choice(WORDS), "rows": [{"n": rng.randint(1, 99)} for _ in range(rng.randint(2, 5))], "empty": []}
    template = "{{title}}|{{#rows}}<{{n}}>{{/rows}}|{{^empty}}none{{/empty}}"
    return "chevron", f"render the Mustache template {template!r} with the data {data} and report the length of the result multiplied by 10, plus the number of '<' in it", f"_t = chevron.render({template!r}, {data})", "len(_t) * 10 + _t.count('<')", ["render"]


def mistune_html(rng):
    ws = rng.sample(WORDS, 4)
    text = f"# {ws[0]}\\n\\n- {ws[1]}\\n- **{ws[2]}**\\n\\n[{ws[3]}](https://example.com)"
    return "mistune", f"convert the Markdown text \"{text}\" to HTML and report the length of the HTML multiplied by 10, plus the number of '<li>' tags in it", f'_h = mistune.html("{text}")', "len(_h) * 10 + _h.count('<li>')", ["html"]


def xmltodict_parse(rng):
    items = [(rng.choice(WORDS), rng.randint(1, 99)) for _ in range(rng.randint(2, 4))]
    xml = "<store>" + "".join(f'<item id="{i}"><name>{n}</name><qty>{q}</qty></item>' for i, (n, q) in enumerate(items)) + "</store>"
    return "xmltodict", f"convert the XML {xml!r} into a dictionary with the package and report the sum of the qty values multiplied by 10, plus the sum of the id attributes", f"_d = xmltodict.parse({xml!r})\n_it = _d['store']['item']\n_it = _it if isinstance(_it, list) else [_it]", "sum(int(i['qty']) for i in _it) * 10 + sum(int(i['@id']) for i in _it)", ["parse"]


def dotenv_values(rng):
    a, b = rng.randint(1, 99), rng.randint(1, 99)
    w = rng.choice(WORDS)
    text = "# config\nPORT=" + str(a) + "\nNAME=\"" + w + " server\"\nexport LIMIT=" + str(b) + "\nPATHX=${NAME}/bin\n"
    return "dotenv", f"read the .env text {text!r} (from a text stream, not a file) with the package, with variable expansion, and report PORT + LIMIT multiplied by 100, plus the length of the value of PATHX", f"import io\n_v = dotenv.dotenv_values(stream=io.StringIO({text!r}))", "(int(_v['PORT']) + int(_v['LIMIT'])) * 100 + len(_v['PATHX'])", ["dotenv_values"]


def docopt_args(rng):
    n, w = rng.randint(1, 99), rng.choice(WORDS)
    usage = "Usage:\n  tool move <name> [--speed=<kn>] [--verbose]\n  tool stop <name>\n\nOptions:\n  --speed=<kn>  Speed [default: 10]."
    argv = rng.choice([f"move {w} --speed={n} --verbose", f"move {w}", f"stop {w}"])
    return "docopt", f"parse the argument list {argv.split()} against the usage text {usage!r} with the package, and report the speed as an integer multiplied by 100, plus 10 if 'move' was chosen, plus 1 if --verbose was given", f"_a = docopt.docopt({usage!r}, argv={argv.split()})", "int(_a['--speed']) * 100 + 10 * int(_a['move']) + int(_a['--verbose'])", ["docopt"]


def click_runner(rng):
    a, b = rng.randint(1, 50), rng.randint(1, 50)
    times = rng.randint(1, 4)
    return "click", f"define a command-line command with two integer arguments a and b and an option --times (default 1) that prints a + b once per time, run it in-process with the package's test runner on the arguments ['{a}', '{b}', '--times', '{times}'], and report the exit code multiplied by 1000, plus the number of output lines, multiplied by 100, plus the first printed number", f"import click.testing\n@click.command()\n@click.argument('a', type=int)\n@click.argument('b', type=int)\n@click.option('--times', default=1, type=int)\ndef _cmd(a, b, times):\n    for _ in range(times):\n        click.echo(a + b)\n_r = click.testing.CliRunner().invoke(_cmd, ['{a}', '{b}', '--times', '{times}'])", "(_r.exit_code * 1000 + len(_r.output.splitlines()) * 100) + int(_r.output.splitlines()[0])", ["command", "argument", "option", "testing.CliRunner", "echo"]


def crontab_slices(rng):
    minute, hour = rng.randint(0, 59), rng.randint(0, 23)
    dows = rng.sample(["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"], 2)
    return "crontab", f"create an in-memory crontab (no user, nothing written), add a job running the command 'echo hi' at minute {minute} past hour {hour} on {dows[0]} and {dows[1]}, and report the length of the job's rendered line multiplied by 10, plus the number of jobs in the crontab", f"_c = crontab.CronTab()\n_j = _c.new(command='echo hi')\n_j.minute.on({minute})\n_j.hour.on({hour})\n_j.dow.on({dows[0]!r}, {dows[1]!r})", "len(str(_j)) * 10 + len(list(_c))", ["CronTab", "CronTab.new"]


def icalendar_events(rng):
    events = [(rng.choice(WORDS), rng.randint(1, 28), rng.randint(1, 5)) for _ in range(rng.randint(2, 4))]
    return "icalendar", f"build a calendar with the all-day-free timed events {[(n, f'2025-03-{d:02d} 09:00, {h} hours') for n, d, h in events]} (summary, start, duration), serialize it to iCalendar text, parse that text back, and report the number of VEVENT components found multiplied by 100, plus the total duration in hours read back from the parsed events", "import datetime\n_cal = icalendar.Calendar()\n_cal.add('prodid', '-//replscout//')\n_cal.add('version', '2.0')\nfor _n, _d, _h in " + repr(events) + ":\n    _e = icalendar.Event()\n    _e.add('summary', _n)\n    _e.add('dtstart', datetime.datetime(2025, 3, _d, 9))\n    _e.add('dtend', datetime.datetime(2025, 3, _d, 9 + _h))\n    _cal.add_component(_e)\n_back = icalendar.Calendar.from_ical(_cal.to_ical())\n_ev = list(_back.walk('VEVENT'))", "len(_ev) * 100 + sum(int((e.decoded('dtend') - e.decoded('dtstart')).total_seconds() // 3600) for e in _ev)", ["Calendar", "Event", "Calendar.from_ical", "Calendar.to_ical"]


def astral_sun(rng):
    city = rng.choice([("Istanbul", "Turkey", "Europe/Istanbul", 41.01, 28.97), ("Oslo", "Norway", "Europe/Oslo", 59.91, 10.75), ("Lima", "Peru", "America/Lima", -12.05, -77.04)])
    m, d = rng.randint(1, 12), rng.randint(1, 28)
    return "astral", f"for {city[0]} (latitude {city[3]}, longitude {city[4]}, time zone {city[2]}), compute the sunrise and sunset on 2025-{m:02d}-{d:02d} in local time and report the sunrise hour multiplied by 100, plus the length of the day in whole minutes, modulo 100", f"import datetime\nimport astral.sun\n_o = astral.LocationInfo({city[0]!r}, {city[1]!r}, {city[2]!r}, {city[3]}, {city[4]})\n_s = astral.sun.sun(_o.observer, date=datetime.date(2025, {m}, {d}), tzinfo=_o.timezone)", "_s['sunrise'].hour * 100 + int((_s['sunset'] - _s['sunrise']).total_seconds() // 60) % 100", ["LocationInfo", "sun.sun"]


def hijri_convert(rng):
    y, m, d = rng.randint(2000, 2030), rng.randint(1, 12), rng.randint(1, 28)
    return "hijri_converter", f"convert the Gregorian date {y}-{m:02d}-{d:02d} to the Hijri calendar and report the Hijri year multiplied by 10000, plus the month multiplied by 100, plus the day", f"_h = hijri_converter.Gregorian({y}, {m}, {d}).to_hijri()", "_h.year * 10000 + _h.month * 100 + _h.day", ["Gregorian", "Gregorian.to_hijri"]


def moneyed_sum(rng):
    xs = [f"{rng.randint(1, 500)}.{rng.randint(0, 99):02d}" for _ in range(rng.randint(3, 5))]
    cur = rng.choice(["EUR", "USD", "TRY"])
    k = rng.randint(2, 5)
    return "moneyed", f"add the amounts {xs} as money in {cur} (exact decimal arithmetic), divide the total by {k}, and report the result in cents (rounded half up to whole cents)", f"import decimal\n_t = sum((moneyed.Money(x, {cur!r}) for x in {xs}), moneyed.Money(0, {cur!r})) / {k}", "int((_t.amount * 100).quantize(decimal.Decimal(1), rounding=decimal.ROUND_HALF_UP))", ["Money"]


def priceparser_parse(rng):
    texts = [f"Price: {rng.randint(1, 999)},{rng.randint(10, 99)} €", f"US ${rng.randint(1, 9)},{rng.randint(100, 999)}.{rng.randint(10, 99)}", f"£{rng.randint(1, 99)}.{rng.randint(10, 99)} incl. VAT", f"{rng.randint(1, 999)} TL"]
    t = rng.choice(texts)
    return "price_parser", f"extract the price from the text \"{t}\" with the package and report the amount in hundredths (amount * 100, as an integer) multiplied by 10, plus the number of characters of the detected currency symbol or code", f"_p = price_parser.Price.fromstring({t!r})", "int(_p.amount * 100) * 10 + len(_p.currency or '')", ["Price", "Price.fromstring"]


def pyphen_hyphen(rng):
    ws = rng.sample(["understanding", "communication", "extraordinary", "international", "responsibility", "approximately", "unbelievable", "photographic"], 3)
    lang = rng.choice(["en_US", "en_GB"])
    return "pyphen", f"hyphenate each of the words {ws} with the {lang} dictionary and report the total number of hyphenation points multiplied by 10, plus the length of the first word's hyphenated form (with '-' inserted)", f"_d = pyphen.Pyphen(lang={lang!r})", f"sum(len(_d.positions(w)) for w in {ws}) * 10 + len(_d.inserted({ws[0]!r}))", ["Pyphen", "Pyphen.positions", "Pyphen.inserted"]


def geopy_distance(rng):
    a = (round(rng.uniform(-60, 60), 3), round(rng.uniform(-170, 170), 3))
    b = (round(rng.uniform(-60, 60), 3), round(rng.uniform(-170, 170), 3))
    return "geopy", f"compute the geodesic distance (on the WGS-84 ellipsoid) between the (latitude, longitude) points {a} and {b} in kilometres, and report it rounded to the nearest integer", "import geopy.distance", f"round(geopy.distance.geodesic({a}, {b}).km)", ["distance.geodesic"]


def stringcase_convert(rng):
    ws = rng.sample(WORDS, 3)
    text = "_".join(ws)
    return "stringcase", f"convert \"{text}\" to camelCase, to PascalCase and to spinal-case with the package, and report the number of uppercase letters in the camelCase form multiplied by 100, plus the number of uppercase letters in the PascalCase form, multiplied by 10, plus the number of '-' in the spinal-case form", "", f"sum(c.isupper() for c in stringcase.camelcase({text!r})) * 100 + sum(c.isupper() for c in stringcase.pascalcase({text!r})) * 10 + stringcase.spinalcase({text!r}).count('-')", ["camelcase", "pascalcase", "spinalcase"]


TEMPLATES = [
    lark_sum, lark_count, parsimonious_kv, regex_fuzzy, regex_props, babel_currency, babel_dates, phonenumbers_parse,
    phonenumbers_format, validators_check, netaddr_cidr, netaddr_merge, shortuuid_encode, xxhash_digest, mmh3_hash,
    toposort_layers, frozendict_ops, cattrs_structure, dacite_from, marshmallow_errors, jinja_render, chevron_render,
    mistune_html, xmltodict_parse, dotenv_values, docopt_args, click_runner, crontab_slices, icalendar_events, astral_sun,
    hijri_convert, moneyed_sum, priceparser_parse, pyphen_hyphen, geopy_distance, stringcase_convert,
]


def make_task(seed: int) -> dict:
    template = TEMPLATES[seed % len(TEMPLATES)]
    rng = random.Random(seed * 6151 + 41)
    package, goal, setup, expression, names = template(rng)
    lines = [f"import {package}"] + ([setup] if setup else []) + [f"answer = {expression}"]
    return {
        "id": f"w{seed}", "seed": seed, "suite": "real-train3", "library": package, "kinds": [f"real:{package}"], "steps": 1,
        "task": f"Using the library, {goal}. Submit the resulting integer.", "solution": "\n".join(lines),
        "source": "", "image": IMAGE, "api_reference": "", "template": template.__name__, "names": names,
    }
