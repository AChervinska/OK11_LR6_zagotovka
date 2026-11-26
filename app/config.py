"""Конфігурація через змінні середовища — той самий підхід, що в ЛР1-ЛР5."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OK11_", env_file=".env", extra="ignore")

    data_dir: str = "data"
    label_studio_dir: str = "label_studio"

    # Скільки найневпевненіших прикладів відбирати в чергу ручної перевірки
    # (крок 3). 12 — свідомо невеликий розмір черги: реалістично для
    # ручного розмічання за одне заняття, а не промислового обсягу.
    review_queue_size: int = 12

    # Рівень значущості для рішення про canary rollout (крок 8-9,
    # поглиблений рівень).
    rollout_alpha: float = 0.05

    # Назви класів — узгоджені з сервісом із ЛР1 (POSITIVE/NEGATIVE).
    positive_label: str = "POSITIVE"
    negative_label: str = "NEGATIVE"
