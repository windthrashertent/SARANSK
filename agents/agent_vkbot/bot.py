from vkbottle.bot import Bot, Message
from vkbottle import Keyboard, KeyboardButtonColor, Text

from shared.config import get_config
from shared import database as db

bot: Bot | None = None


def get_bot() -> Bot:
    global bot
    if bot is None:
        cfg = get_config()
        db.init_db(cfg.database.abs_path)
        token = cfg.vk.token or "stub_token"
        bot = Bot(token=token)
        _register_handlers(bot)
    return bot


def _main_keyboard() -> str:
    kb = (
        Keyboard(one_time=False, inline=False)
        .add(Text("Оценка материала"), color=KeyboardButtonColor.PRIMARY)
        .add(Text("Последовательное изучение"), color=KeyboardButtonColor.PRIMARY)
        .row()
        .add(Text("Уровень сложности"), color=KeyboardButtonColor.SECONDARY)
        .add(Text("Время освоения"), color=KeyboardButtonColor.SECONDARY)
        .row()
        .add(Text("Траектория"), color=KeyboardButtonColor.POSITIVE)
    )
    return kb.get_json()


def _format_material_short(m: dict) -> str:
    lines = [
        f"ID: {m['id']} | {m['subject']} — {m['topic']}",
        f"Тип: {m.get('class_type', 'N/A')}",
        f"Модерация: {m['moderation_verdict']}",
    ]
    if m.get("complexity_level"):
        lines.append(f"Сложность: {m['complexity_level']}")
    if m.get("estimated_time_hours"):
        lines.append(f"Время: {m['estimated_time_hours']:.1f} ч")
    return "\n".join(lines)


def _register_handlers(b: Bot) -> None:

    @b.on.message(text="Начать")
    @b.on.message(text="начать")
    @b.on.message(text="start")
    async def start_handler(message: Message):
        await message.answer(
            "Добро пожаловать! Выберите действие:",
            keyboard=_main_keyboard(),
        )

    @b.on.message(text="Оценка материала")
    async def rate_material_handler(message: Message):
        materials = db.get_all_materials()
        if not materials:
            await message.answer("Материалов пока нет.", keyboard=_main_keyboard())
            return
        lines = ["Материалы для оценки:\n"]
        for m in materials[:10]:
            compliance = db.get_compliance_for_material(m["id"])
            compliant = sum(1 for c in compliance if c["is_compliant"])
            total = len(compliance)
            ratio = f"{compliant}/{total}" if total > 0 else "N/A"
            lines.append(f"ID {m['id']}: {m['subject']} — {m['topic']}")
            lines.append(f"  Соответствие: {ratio}")
            lines.append(f"  Модерация: {m['moderation_verdict']}")
            lines.append("")
        await message.answer("\n".join(lines), keyboard=_main_keyboard())

    @b.on.message(text="Последовательное изучение")
    async def sequential_handler(message: Message):
        materials = db.get_all_materials()
        seq = [m for m in materials if m.get("cluster_sequential") is not None]
        if not seq:
            await message.answer(
                "Последовательная кластеризация не выполнена.",
                keyboard=_main_keyboard(),
            )
            return
        clusters: dict[int, list] = {}
        for m in seq:
            clusters.setdefault(m["cluster_sequential"], []).append(m)
        lines = ["Последовательное изучение:\n"]
        for cid in sorted(clusters.keys()):
            lines.append(f"--- Кластер {cid} ({len(clusters[cid])} мат.) ---")
            for m in clusters[cid][:5]:
                lines.append(f"  {_format_material_short(m)}")
            lines.append("")
        await message.answer("\n".join(lines[:80]), keyboard=_main_keyboard())

    @b.on.message(text="Уровень сложности")
    async def complexity_handler(message: Message):
        materials = db.get_all_materials()
        with_level = [m for m in materials if m.get("complexity_level")]
        if not with_level:
            await message.answer("Уровни сложности не определены.", keyboard=_main_keyboard())
            return
        levels: dict[str, list] = {}
        for m in with_level:
            levels.setdefault(m["complexity_level"], []).append(m)
        lines = ["Материалы по уровням сложности:\n"]
        for lvl in ["начальный", "средний", "продвинутый"]:
            mats = levels.get(lvl, [])
            lines.append(f"--- {lvl.upper()} ({len(mats)}) ---")
            for m in mats[:5]:
                lines.append(f"  ID {m['id']}: {m['subject']} — {m['topic']}")
            lines.append("")
        await message.answer("\n".join(lines), keyboard=_main_keyboard())

    @b.on.message(text="Время освоения")
    async def time_handler(message: Message):
        materials = db.get_all_materials()
        with_time = [m for m in materials if m.get("estimated_time_hours")]
        if not with_time:
            await message.answer("Время освоения не рассчитано.", keyboard=_main_keyboard())
            return
        with_time.sort(key=lambda m: m["estimated_time_hours"])
        total = sum(m["estimated_time_hours"] for m in with_time)
        avg = total / len(with_time)
        lines = [
            f"Всего материалов с оценкой: {len(with_time)}",
            f"Общее время: {total:.1f} ч",
            f"Среднее: {avg:.1f} ч\n",
            "Топ-5 по времени:",
        ]
        for m in with_time[-5:]:
            lines.append(f"  ID {m['id']}: {m['subject']} — {m['estimated_time_hours']:.1f} ч")
        await message.answer("\n".join(lines), keyboard=_main_keyboard())

    @b.on.message(text="Траектория")
    async def trajectory_handler(message: Message):
        materials = db.get_all_materials()
        subjects = list({m["subject"] for m in materials})
        if not subjects:
            await message.answer("Нет материалов для траектории.", keyboard=_main_keyboard())
            return
        subj = subjects[0]
        from agents.agent_predictor.predictor import build_trajectory as _build
        from shared.models import TrajectoryRequest
        req = TrajectoryRequest(subject=subj, available_hours=0, preferred_complexity="medium")
        traj = _build(req)
        lines = [
            f"Траектория: {traj.subject}",
            f"Материалов: {len(traj.materials)}",
            f"Время: {traj.total_hours:.1f} ч",
            f"{traj.description}\n",
        ]
        for i, m in enumerate(traj.materials[:10], 1):
            lines.append(
                f"{i}. {m.topic} ({m.complexity_level or 'N/A'},"
                f" {m.estimated_time_hours or 0:.1f} ч)"
            )
        await message.answer("\n".join(lines), keyboard=_main_keyboard())

    @b.on.message()
    async def fallback_handler(message: Message):
        await message.answer(
            "Используйте кнопки для навигации или напишите 'Начать'.",
            keyboard=_main_keyboard(),
        )
