import hashlib

import dash
from dash import dcc, html, Input, Output, State, no_update
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

from shared.config import get_config
from shared import database as db
from agents.agent_dataset.dataset_builder import build_dataset

_USERS = {}


def _hash_pw(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()


def _init_users():
    all_u = db.get_all_users()
    if not all_u:
        db.insert_user("admin", _hash_pw("admin"), "admin")
        db.insert_user("viewer", _hash_pw("viewer"), "viewer")
        all_u = db.get_all_users()
    for u in all_u:
        full = db.get_user(u["username"])
        if full:
            _USERS[u["username"]] = {"password_hash": full["password_hash"], "role": full["role"]}


def create_app() -> dash.Dash:
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    _init_users()

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.title = "Аналитический дашборд"

    app.layout = html.Div([
        dcc.Store(id="session-role", data=""),
        dcc.Store(id="session-user", data=""),

        html.Div(id="login-section", children=[
            html.H2("Авторизация"),
            html.Div([
                html.Label("Логин:"),
                dcc.Input(
                    id="login-user", type="text",
                    placeholder="username",
                ),
                html.Br(),
                html.Label("Пароль:"),
                dcc.Input(
                    id="login-pass", type="password",
                    placeholder="password",
                ),
                html.Br(), html.Br(),
                html.Button("Войти", id="login-btn", n_clicks=0),
                html.Div(id="login-msg", style={"color": "red", "marginTop": "10px"}),
            ], style={"maxWidth": "300px", "margin": "50px auto"}),
        ]),

        html.Div(id="dashboard-section", style={"display": "none"}, children=[
            html.Div([
                html.H2("Аналитический дашборд", style={"display": "inline-block"}),
                html.Span(id="user-info", style={"marginLeft": "20px", "color": "#666"}),
                html.Button("Выйти", id="logout-btn", n_clicks=0,
                            style={"float": "right", "marginTop": "10px"}),
            ]),
            html.Hr(),
            dcc.Tabs(id="analytics-tabs", value="tab-coverage", children=[
                dcc.Tab(label="Покрытие тем", value="tab-coverage"),
                dcc.Tab(label="Доля сгенерированных", value="tab-generated"),
                dcc.Tab(label="Типы занятий", value="tab-class-types"),
                dcc.Tab(label="Обеспеченность требований", value="tab-compliance"),
                dcc.Tab(label="TOP требований", value="tab-top-reqs", id="tab-top-reqs-el"),
                dcc.Tab(
                    label="Исходные vs Сгенерированные",
                    value="tab-orig-vs-gen",
                    id="tab-orig-vs-gen-el",
                ),
                dcc.Tab(label="Управление", value="tab-admin", id="tab-admin-el"),
            ]),
            html.Div(id="tab-content", style={"padding": "20px"}),
            dcc.Interval(id="auto-refresh", interval=30_000, n_intervals=0),
        ]),
    ])

    _register_callbacks(app)
    return app


def _register_callbacks(app: dash.Dash):

    @app.callback(
        Output("session-role", "data"),
        Output("session-user", "data"),
        Output("login-msg", "children"),
        Input("login-btn", "n_clicks"),
        State("login-user", "value"),
        State("login-pass", "value"),
        prevent_initial_call=True,
    )
    def do_login(n, user, pw):
        if not user or not pw:
            return no_update, no_update, "Введите логин и пароль"
        u = _USERS.get(user)
        if u and u["password_hash"] == _hash_pw(pw):
            return u["role"], user, ""
        return no_update, no_update, "Неверный логин или пароль"

    @app.callback(
        Output("login-section", "style"),
        Output("dashboard-section", "style"),
        Output("user-info", "children"),
        Output("tab-top-reqs-el", "disabled"),
        Output("tab-orig-vs-gen-el", "disabled"),
        Output("tab-admin-el", "disabled"),
        Output("tab-top-reqs-el", "style"),
        Output("tab-orig-vs-gen-el", "style"),
        Output("tab-admin-el", "style"),
        Input("session-role", "data"),
        Input("session-user", "data"),
    )
    def toggle_sections(role, user):
        if not role:
            return (
                {"display": "block"},
                {"display": "none"},
                "",
                True, True, True,
                {"display": "none"}, {"display": "none"}, {"display": "none"},
            )
        is_admin = role == "admin"
        hidden = {"display": "none"}
        visible = {}
        return (
            {"display": "none"},
            {"display": "block"},
            f"  [{user} / {role}]",
            not is_admin, not is_admin, not is_admin,
            visible if is_admin else hidden,
            visible if is_admin else hidden,
            visible if is_admin else hidden,
        )

    @app.callback(
        Output("session-role", "data", allow_duplicate=True),
        Output("session-user", "data", allow_duplicate=True),
        Input("logout-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def do_logout(n):
        return "", ""

    @app.callback(
        Output("tab-content", "children"),
        Input("analytics-tabs", "value"),
        Input("auto-refresh", "n_intervals"),
        State("session-role", "data"),
    )
    def render_tab(tab, n_intervals, role):
        if not role:
            return html.P("")

        admin_tabs = {"tab-top-reqs", "tab-orig-vs-gen", "tab-admin"}
        if role != "admin" and tab in admin_tabs:
            return html.P("Доступ запрещён. Эта вкладка доступна только администратору.")

        df = build_dataset()
        if df.empty:
            return html.P("Нет данных. Загрузите материалы через agent_loader.")

        if tab == "tab-coverage":
            return _tab_coverage(df)
        elif tab == "tab-generated":
            return _tab_generated(df)
        elif tab == "tab-class-types":
            return _tab_class_types(df)
        elif tab == "tab-compliance":
            return _tab_compliance(df)
        elif tab == "tab-top-reqs":
            return _tab_top_requirements()
        elif tab == "tab-orig-vs-gen":
            return _tab_orig_vs_gen(df)
        elif tab == "tab-admin":
            return _tab_admin()
        return html.P("Вкладка не найдена")


def _tab_coverage(df: pd.DataFrame):
    by_subj = df.groupby("subject").agg(
        total=("id", "count"),
        topics=("topic", "nunique"),
    ).reset_index()
    fig = px.bar(by_subj, x="subject", y="total", color="subject",
                 title="Покрытие тем по дисциплинам",
                 labels={"total": "Материалов", "subject": "Дисциплина"})
    return html.Div([
        dcc.Graph(figure=fig),
        html.P(f"Дисциплин: {by_subj['subject'].nunique()}, "
               f"тем: {df['topic'].nunique()}, материалов: {len(df)}"),
    ])


def _tab_generated(df: pd.DataFrame):
    gen = df["is_generated"].sum()
    orig = len(df) - gen
    fig = px.pie(values=[orig, gen], names=["Исходные", "Сгенерированные"],
                 title="Доля сгенерированных материалов",
                 color_discrete_sequence=["#3498db", "#e74c3c"])
    return html.Div([
        dcc.Graph(figure=fig),
        html.P(f"Исходных: {orig}, сгенерированных: {gen} ({gen/len(df)*100:.1f}%)"),
    ])


def _tab_class_types(df: pd.DataFrame):
    ct = df["class_type"].fillna("не указан").replace("", "не указан")
    counts = ct.value_counts().reset_index()
    counts.columns = ["class_type", "count"]
    fig = px.bar(counts, x="class_type", y="count",
                 title="Распределение по типам занятий",
                 labels={"class_type": "Тип", "count": "Количество"})
    return dcc.Graph(figure=fig)


def _tab_compliance(df: pd.DataFrame):
    matrix = db.get_compliance_matrix()
    if not matrix:
        return html.P("Нет данных о соответствии требованиям")
    mdf = pd.DataFrame(matrix)
    by_req = mdf.groupby("requirement_text").agg(
        compliant=("is_compliant", "sum"),
        total=("is_compliant", "count"),
    ).reset_index()
    by_req["ratio"] = by_req["compliant"] / by_req["total"]
    fig = px.bar(by_req, x="requirement_text", y="ratio",
                 title="Обеспеченность методических требований",
                 labels={"ratio": "Доля соответствия", "requirement_text": "Требование"})
    fig.update_layout(xaxis_tickangle=-45)
    return dcc.Graph(figure=fig)


def _tab_top_requirements():
    matrix = db.get_compliance_matrix()
    if not matrix:
        return html.P("Нет данных")
    mdf = pd.DataFrame(matrix)
    worst = mdf.groupby("requirement_text").agg(
        compliant=("is_compliant", "sum"),
        total=("is_compliant", "count"),
    ).reset_index()
    worst["non_compliant"] = worst["total"] - worst["compliant"]
    worst = worst.sort_values("non_compliant", ascending=False).head(5)
    fig = px.bar(worst, x="requirement_text", y="non_compliant",
                 title="TOP-5 невыполненных требований",
                 labels={"non_compliant": "Несоответствий", "requirement_text": "Требование"},
                 color_discrete_sequence=["#e74c3c"])
    fig.update_layout(xaxis_tickangle=-45)
    return dcc.Graph(figure=fig)


def _tab_orig_vs_gen(df: pd.DataFrame):
    if "compliance_ratio" not in df.columns:
        return html.P("Нет данных о compliance_ratio")
    orig = df[df["is_generated"] == 0]
    gen = df[df["is_generated"] == 1]
    fig = go.Figure()
    if not orig.empty:
        fig.add_trace(go.Box(
            y=orig["compliance_ratio"], name="Исходные",
            marker_color="#3498db",
        ))
    if not gen.empty:
        fig.add_trace(go.Box(
            y=gen["compliance_ratio"], name="Сгенерированные",
            marker_color="#e74c3c",
        ))
    fig.update_layout(
        title="Сравнение качества: исходные vs сгенерированные",
        yaxis_title="Compliance ratio",
    )
    return dcc.Graph(figure=fig)


def _tab_admin():
    users = db.get_all_users()
    rows = []
    for u in users:
        full = db.get_user(u["username"])
        if full:
            rows.append({"Логин": full["username"], "Роль": full["role"]})
    udf = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Логин", "Роль"])
    materials = db.get_all_materials()
    reqs = db.get_all_requirements()
    return html.Div([
        html.H4("Панель администратора"),
        html.P(
            f"Пользователей: {len(rows)},"
            f" материалов: {len(materials)},"
            f" требований: {len(reqs)}"
        ),
        html.H5("Пользователи"),
        html.Table(
            [html.Tr([html.Th(c) for c in udf.columns])] +
            [html.Tr([html.Td(udf.iloc[i][c]) for c in udf.columns]) for i in range(len(udf))],
            style={"border": "1px solid #ccc", "borderCollapse": "collapse", "width": "50%"},
        ) if not udf.empty else html.P("Нет пользователей"),
    ])


def run_server():
    cfg = get_config()
    app = create_app()
    app.run(host=cfg.dashboard.host, port=cfg.dashboard.port, debug=False)


if __name__ == "__main__":
    run_server()
