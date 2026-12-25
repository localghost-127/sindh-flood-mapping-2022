"""The paper quotes the data: generated files are current, and no result is typed by hand in main.tex."""
import importlib.util
import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / 'paper'


def test_generated_numbers_match_the_data():
    spec = importlib.util.spec_from_file_location('make_numbers', PAPER / 'make_numbers.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    for name, text in m.render().items():
        assert (PAPER / name).read_text(encoding='utf8') == text, f'{name} is stale: run python paper/make_numbers.py'


def test_every_macro_used_is_defined():
    tex = (PAPER / 'main.tex').read_text(encoding='utf8')
    defined = set(re.findall(r'\\newcommand\{\\(\w+)\}', (PAPER / 'numbers.tex').read_text(encoding='utf8')))
    used = set(re.findall(r'\\((?:Pix|Cls|Chp|Sindh|Base|Crc)[A-Za-z]+)', tex))
    assert used and used <= defined, used - defined


def test_no_hand_typed_numbers():
    tex = (PAPER / 'main.tex').read_text(encoding='utf8').split(r'\begin{abstract}')[1]
    tex = re.sub(r'(?<!\\)%.*', '', tex)
    tex = re.sub(r'\\(cite|ref|label|includegraphics|input|bibliography\w*)(\[[^]]*\])?\{[^}]*\}', '', tex)
    tex = re.sub(r'\\cmidrule\(\w+\)\{[^}]*\}', '', tex)                                         # table layout
    tex = re.sub(r'Sen1Floods11|Sentinel-[12]|ResNet-34|\\PixelSize', '', tex)
    tex = re.sub(r'(10|90|95)\\%( target| level| of their| coverage|,| chip-boot| range)', '', re.sub(r'\s+', ' ', tex))
    typed = [t for t in re.findall(r'(?<![\w^{])\d[\d.,]*\d|(?<![\w^{])[2-9]\b', tex)]      # 0, 1 and exponents are maths
    assert not typed, typed
