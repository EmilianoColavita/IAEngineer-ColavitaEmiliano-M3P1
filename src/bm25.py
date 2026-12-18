"""BM25: búsqueda léxica (por palabras exactas), escrita a mano para entenderla.

Para cada término de la pregunta que aparece en un chunk, suma:

    idf(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · largo_chunk / largo_promedio))

  - tf: cuántas veces aparece el término en el chunk (con rendimiento decreciente, por k1).
  - idf: cuán raro es el término en el corpus. "#it-ops" (1 chunk) pesa mucho; "nubbix" (todos)
    casi nada. Es lo que hace que un código exacto gane aunque el resto de la pregunta no coincida.
  - b: penaliza chunks largos (más palabras = más chances de coincidir por azar).

Dónde gana: nombres propios, códigos, canales, montos ("#it-ops", "ExpenseHub", "CFO").
Dónde pierde: sinónimos ("sueldo" no coincide con "haberes"). Por eso se combina con la vectorial.
"""

import math
import re
import unicodedata
from collections import Counter

K1 = 1.5
B = 0.75

# Stopwords mínimas en español: palabras tan comunes que no ayudan a distinguir chunks.
STOPWORDS = set("""a al algo como con cual cuales cuando cuanto cuanta cuantos cuantas de del el
en es esta este esto hay la las le les lo los me mi mis o para pero por puedo puede que se si sin
sobre su sus tengo tiene un una unos unas y ya yo""".split())

# Token: palabra alfanumérica, opcionalmente con prefijo # o $ y separadores internos
# (#it-ops, $45,000, it@nubbix.com quedan enteros, como los escribe un empleado).
_TOKEN_RE = re.compile(r"[#$]?[a-z0-9]+(?:[-.,@/][a-z0-9]+)*")


def _stem(token: str) -> str:
    """Stemming grosero de plurales: 'licencias' → 'licencia', 'dias' → 'dia'. Códigos intactos."""
    if token[0] in "#$" or any(ch.isdigit() for ch in token):
        return token
    if len(token) > 5 and token.endswith("es"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    ascii_text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [_stem(t) for t in _TOKEN_RE.findall(ascii_text) if t not in STOPWORDS]


class BM25:
    def __init__(self, ids: list[str], texts: list[str], k1: float = K1, b: float = B):
        self.ids = ids
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        n = len(texts)
        df = Counter(term for tf in self.tfs for term in tf)
        # idf con +1 adentro del log: nunca negativo, aunque un término esté en todos los chunks.
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for tf, length in zip(self.tfs, self.lengths):
            s = 0.0
            for t in terms:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        """Los k ids con mayor score (> 0), del más al menos relevante."""
        ranked = sorted(zip(self.ids, self.scores(query)), key=lambda x: x[1], reverse=True)
        return [(i, round(s, 4)) for i, s in ranked[:k] if s > 0]
