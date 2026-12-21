"""Carga de prompts versionados desde `prompts/*.yaml` (reutilizado del M1).

Cambio respecto del M1: la plantilla del mensaje user recibe varios campos (pregunta, contexto,
respuesta...) en lugar de uno solo, porque la generación y los jueces necesitan cosas distintas.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


class PromptError(Exception):
    """El prompt pedido no existe o su YAML está mal formado."""


class PromptTemplate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    version: int
    purpose: str  # agent | router | specialist | synthesis | judge
    description: str
    system: str
    user_template: str
    refusal_message: str | None = None  # solo generación: el texto exacto del rechazo honesto

    def render_system(self, **fields: str) -> str:
        """Reemplaza `{campo}` por su valor (ej. `domain` en el prompt de especialista).

        Con `replace` y no con `.format`: los prompts pueden mostrar JSON con llaves literales.
        """
        text = self.system
        if self.refusal_message is not None:
            text = text.replace("{refusal_message}", self.refusal_message)
        for key, value in fields.items():
            text = text.replace("{" + key + "}", value)
        return text

    def render_user(self, **fields: str) -> str:
        return self.user_template.format(**fields)


def available_prompts() -> list[str]:
    return sorted(p.stem for p in PROMPTS_DIR.glob("*.yaml"))


def load_prompt(name: str) -> PromptTemplate:
    disponibles = available_prompts()
    if name not in disponibles:  # solo nombres de la lista: evita rutas raras como "../.env"
        raise PromptError(f"No existe el prompt '{name}'. Disponibles: {', '.join(disponibles)}")
    try:
        data = yaml.safe_load((PROMPTS_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
        return PromptTemplate.model_validate(data)
    except (yaml.YAMLError, ValidationError) as e:
        raise PromptError(f"El prompt '{name}' tiene un formato inválido:\n{e}") from e
