"""Cálculo II interativo. Para rodar:  streamlit run calculo2.py"""
import re

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application,
                                        parse_expr, standard_transformations)

st.set_page_config(page_title="Cálculo II interativo", page_icon="📐", layout="wide")

T = sp.Symbol("t", real=True)
NOMES = {"t": T, "sin": sp.sin, "sen": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp,
         "ln": sp.log, "log": sp.log, "sqrt": sp.sqrt, "raiz": sp.sqrt, "abs": sp.Abs, "pi": sp.pi}

# Mapa do curso: unidade -> [(tópico, ideia de interação)]
CURSO = {
    "1. Funções vetoriais": [
        ("1.1 Funções vetoriais e curvas espaciais", "Voo de um drone, adivinhar a curva, laboratório ao vivo"),
        ("1.2 Derivadas e integrais", "Secante virando tangente com um controle deslizante"),
        ("1.3 Comprimento de arco", "Somar segmentos e ver o total convergir para a integral")],
    "2. Aplicações das funções vetoriais": [
        ("2.1 Vetores T, N e B", "Triedro andando sobre a curva"),
        ("2.2 Curvatura", "Círculo osculador numa montanha-russa"),
        ("2.3 Velocidade e aceleração", "Jogo de lançamento: acertar o alvo")],
    "3. Funções de várias variáveis": [
        ("3.1 Domínio e imagem", "Turma pinta o domínio antes de o programa revelar"),
        ("3.2 Limites", "Chegar ao ponto por caminhos diferentes e comparar"),
        ("3.3 Continuidade", "Zoom em superfícies com furos e saltos")],
    "4. Derivadas parciais": [
        ("4.1 Derivadas parciais", "Cortar a superfície com planos e ver a inclinação"),
        ("4.2 Regra da cadeia", "Formiga andando numa chapa aquecida"),
        ("4.3 Ordem superior", "Comparar as derivadas mistas em exemplos da turma")],
    "5. Direcional, gradiente e plano tangente": [
        ("5.1 Derivada direcional", "Girar a direção e ver a inclinação mudar"),
        ("5.2 Vetor gradiente", "Alpinista no nevoeiro procurando o pico"),
        ("5.3 Plano tangente", "Zoom até a superfície parecer plana")],
    "6. Integração múltipla": [
        ("6.1 Integral dupla", "Prismas de Riemann que se refinam"),
        ("6.2 Aplicações", "Achar o centro de massa e equilibrar a placa"),
        ("6.3 Integral tripla", "Montar o sólido fatia por fatia")],
    "7. Integrais de linha": [
        ("7.1 Campos vetoriais", "Soltar partículas no campo e prever o caminho"),
        ("7.2 Integrais de linha", "Qual caminho gasta mais trabalho?"),
        ("7.3 Teorema de Green", "Somar as pequenas circulações e ver o interior se cancelar")],
    "8. Integrais de superfície": [
        ("8.1 Integrais de superfície", "Ladrilhar a superfície com pequenos planos"),
        ("8.2 Teorema da divergência", "Contar o fluxo que sai de uma caixa"),
        ("8.3 Teorema de Stokes", "Trocar a superfície mantendo a borda")],
}


# ---------- funções auxiliares ----------
def interpretar(texto):
    """Converte o texto digitado em expressão, aceitando só t, números e funções conhecidas."""
    texto = texto.strip()
    if not texto or len(texto) > 80 or not re.fullmatch(r"[0-9A-Za-z+\-*/^()., ]+", texto):
        raise ValueError(f"não entendi '{texto}'")
    desconhecidos = [n for n in re.findall(r"[A-Za-z]+", texto) if n not in NOMES]
    if desconhecidos:
        raise ValueError(f"não conheço '{desconhecidos[0]}'")
    if re.search(r"(\*\*|\^)\s*\d{3,}|(\*\*|\^).*(\*\*|\^).*(\*\*|\^)", texto):
        raise ValueError("expoente grande demais")
    regras = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(texto, local_dict=NOMES, transformations=regras)


def avaliar(expr, ts):
    with np.errstate(all="ignore"):
        v = sp.lambdify(T, expr, "numpy")(ts.astype(complex))
        v = np.broadcast_to(np.asarray(v, dtype=complex), ts.shape)
    return np.where(np.isfinite(v) & (np.abs(v.imag) < 1e-9), v.real, np.nan)


def layout(fig, altura=520):
    fig.update_layout(height=altura, margin=dict(l=0, r=0, t=10, b=0), showlegend=False,
                      scene=dict(aspectmode="cube"))
    return fig


def linha(x, y, z, cor="#2563eb", largura=6):
    return go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=cor, width=largura))


def mostrar(fig, chave):
    st.plotly_chart(fig, width="stretch", key=chave)


# ---------- aula 1.1 ----------
def provocacao():
    st.subheader("Um drone decola girando. Como dizer onde ele está a cada instante?")
    st.write("**Pergunte à turma:** quantos números são necessários? Eles dependem de quê?")
    ts = np.linspace(0, 6 * np.pi, 300)
    x, y, z = np.cos(ts), np.sin(ts), ts / 4
    fig = go.Figure([linha(x[:1], y[:1], z[:1]),
                     go.Scatter3d(x=x[:1], y=y[:1], z=z[:1], mode="markers",
                                  marker=dict(size=8, color="#dc2626"))])
    fig.frames = [go.Frame(data=[linha(x[:i], y[:i], z[:i]),
                                 go.Scatter3d(x=[x[i - 1]], y=[y[i - 1]], z=[z[i - 1]])])
                  for i in range(2, 301, 4)]
    layout(fig)
    fig.update_layout(
        scene=dict(xaxis_range=[-1.3, 1.3], yaxis_range=[-1.3, 1.3], zaxis_range=[0, 5]),
        updatemenus=[dict(type="buttons", x=0.02, y=0.95, buttons=[dict(
            label="▶ Decolar", method="animate",
            args=[None, dict(frame=dict(duration=60, redraw=True), transition=dict(duration=0),
                             fromcurrent=False)])])])
    mostrar(fig, "drone")


def conceito():
    st.subheader("A ideia: entra um número, sai um vetor")
    st.latex(r"\mathbf{r}(t)=\langle x(t),\,y(t),\,z(t)\rangle")
    t = st.slider("Instante t", 0.0, float(6 * np.pi), 2.0, 0.1)
    ts = np.linspace(0, 6 * np.pi, 400)
    p = (np.cos(t), np.sin(t), t / 4)
    col1, col2 = st.columns([1, 2])
    with col1:
        st.latex(r"\mathbf{r}(t)=\langle \cos t,\ \operatorname{sen} t,\ t/4\rangle")
        for nome, valor in zip("xyz", p):
            st.metric(f"{nome}(t)", f"{valor:.2f}")
    with col2:
        fig = go.Figure([linha(np.cos(ts), np.sin(ts), ts / 4, "#93c5fd", 4),
                         linha([0, p[0]], [0, p[1]], [0, p[2]], "#dc2626", 9),
                         go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers",
                                      marker=dict(size=7, color="#dc2626"))])
        layout(fig).update_layout(uirevision="fixo")
        mostrar(fig, "vetor")

    st.divider()
    st.subheader("Domínio e limite: componente por componente")
    st.latex(r"\mathbf{r}(t)=\langle t^3,\ \ln(3-t),\ \sqrt{t}\,\rangle")
    st.write("**Pergunte:** para quais valores de t as três componentes existem ao mesmo tempo?")
    if st.toggle("Revelar o domínio"):
        st.latex(r"t^3:\ \mathbb{R}\qquad \ln(3-t):\ t<3\qquad \sqrt t:\ t\ge 0")
        st.success("Domínio: a interseção, [0, 3)")
    if st.toggle("Revelar o limite quando t → 1"):
        st.latex(r"\lim_{t\to 1}\mathbf{r}(t)=\langle 1,\ \ln 2,\ 1\rangle")


ADIVINHAS = [
    (r"\langle 2\cos t,\ 2\,\mathrm{sen}\,t,\ 1\rangle", "B",
     "z é constante: uma circunferência de raio 2 no plano z = 1.",
     lambda s: (2 * np.cos(s), 2 * np.sin(s), 0 * s + 1)),
    (r"\langle t\cos t,\ t\,\mathrm{sen}\,t,\ t\rangle", "C",
     "O raio e a altura crescem juntos: a curva fica sobre o cone z² = x² + y².",
     lambda s: (s * np.cos(s), s * np.sin(s), s)),
    (r"\langle 1+t,\ 2-t,\ 3t\rangle", "A",
     "Cada componente é de 1º grau: é uma reta com direção ⟨1, −1, 3⟩.",
     lambda s: (1 + s, 2 - s, 3 * s)),
]
OPCOES = {"A": lambda s: (1 + s, 2 - s, 3 * s),
          "B": lambda s: (2 * np.cos(s), 2 * np.sin(s), 0 * s + 1),
          "C": lambda s: (s * np.cos(s), s * np.sin(s), s)}


def adivinhe():
    st.subheader("Chute antes de ver: qual gráfico é esta curva?")
    n = st.radio("Rodada", [1, 2, 3], horizontal=True)
    formula, certa, explicacao, _ = ADIVINHAS[n - 1]
    st.latex(r"\mathbf{r}(t)=" + formula)
    ts = np.linspace(0, 4 * np.pi, 400)
    for col, (letra, f) in zip(st.columns(3), OPCOES.items()):
        with col:
            st.markdown(f"### {letra}")
            mostrar(layout(go.Figure(linha(*f(ts))), 330), f"op{letra}")

    st.write("**Votação por mão levantada** (anote os votos):")
    votos = {letra: col.number_input(f"Votos em {letra}", 0, 200, 0, key=f"v{n}{letra}")
             for col, letra in zip(st.columns(3), OPCOES)}
    if st.toggle("Revelar a resposta", key=f"rev{n}"):
        st.success(f"Resposta: **{certa}**. {explicacao}")
        total = sum(votos.values())
        if total:
            st.info(f"{100 * votos[certa] / total:.0f}% da turma acertou.")


def laboratorio():
    st.subheader("Laboratório: a turma inventa, o programa desenha")
    st.caption("Use t, sin, cos, tan, exp, ln, sqrt, abs, pi. Exemplos: t^2, 3cos(2t), t/4")
    exemplos = {"Hélice": ("cos(t)", "sin(t)", "t/4"),
                "Nó toroidal": ("(2+cos(3t))*cos(2t)", "(2+cos(3t))*sin(2t)", "sin(3t)"),
                "Cúbica retorcida": ("t", "t^2", "t^3"),
                "Sela": ("cos(t)", "sin(t)", "cos(2t)")}

    def carregar():
        st.session_state.cx, st.session_state.cy, st.session_state.cz = exemplos[st.session_state.ex]

    st.selectbox("Começar por um exemplo", list(exemplos), key="ex", on_change=carregar)
    if "cx" not in st.session_state:
        carregar()
    textos = [col.text_input(f"{nome}(t)", key=f"c{nome}")
              for col, nome in zip(st.columns(3), "xyz")]
    a, b = st.slider("Intervalo de t", -20.0, 20.0, (0.0, 12.6), 0.1)
    try:
        exprs = [interpretar(s) for s in textos]
        ts = np.linspace(a, b, 1500)
        pts = [avaliar(e, ts) for e in exprs]
    except Exception as erro:
        st.warning(f"Confira a fórmula: {erro}")
        return
    st.latex(r"\mathbf{r}(t)=\left\langle " + ",\\ ".join(sp.latex(e) for e in exprs) + r"\right\rangle")
    if not np.any(np.all(np.isfinite(pts), axis=0)):
        st.warning("Nenhum ponto existe nesse intervalo. Boa hora para discutir o domínio!")
        return
    mostrar(layout(go.Figure(linha(*pts)), 600), "lab")


def desafio():
    st.subheader("Desafio em grupo: parametrize a interseção")
    st.write("Encontrem **r(t)**, com 0 ≤ t ≤ 2π, para a curva onde o cilindro encontra o plano:")
    st.latex(r"x^2+y^2=1 \qquad\text{e}\qquad y+z=2")
    cols = st.columns(3)
    textos = [c.text_input(f"{n}(t) do grupo", key=f"d{n}") for c, n in zip(cols, "xyz")]

    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, 4, 2))
    gx, gy = np.meshgrid(np.linspace(-1.4, 1.4, 2), np.linspace(-1.4, 1.4, 2))
    fig = go.Figure([
        go.Surface(x=np.cos(u), y=np.sin(u), z=v, opacity=0.35, showscale=False, colorscale="Blues"),
        go.Surface(x=gx, y=gy, z=2 - gy, opacity=0.45, showscale=False, colorscale="Oranges")])

    if all(textos):
        try:
            ts = np.linspace(0, 2 * np.pi, 400)
            x, y, z = (avaliar(interpretar(s), ts) for s in textos)
        except Exception as erro:
            st.warning(f"Confira a fórmula: {erro}")
        else:
            fig.add_trace(linha(x, y, z, "#dc2626", 9))
            no_cilindro = np.allclose(x**2 + y**2, 1, atol=1e-6)
            no_plano = np.allclose(y + z, 2, atol=1e-6)
            angulo = np.unwrap(np.arctan2(y, x))
            volta = no_cilindro and np.ptp(angulo) >= 2 * np.pi - 0.05
            if no_cilindro and no_plano and volta:
                st.success("Acertaram! A curva está nas duas superfícies e dá a volta completa.")
                st.balloons()
            else:
                st.error(f"Ainda não.  No cilindro: {'✅' if no_cilindro else '❌'}   "
                         f"No plano: {'✅' if no_plano else '❌'}   "
                         f"Volta completa: {'✅' if volta else '❌'}")
    layout(fig, 560)
    mostrar(fig, "desafio")
    if st.toggle("Mostrar uma solução"):
        st.latex(r"\mathbf{r}(t)=\langle \cos t,\ \mathrm{sen}\,t,\ 2-\mathrm{sen}\,t\rangle")


ETAPAS = {"1 · Provocação": provocacao, "2 · Conceito": conceito, "3 · Chute antes de ver": adivinhe,
          "4 · Laboratório": laboratorio, "5 · Desafio": desafio}

# ---------- navegação ----------
with st.sidebar:
    st.title("📐 Cálculo II")
    unidade = st.selectbox("Unidade", list(CURSO))
    topico = st.radio("Tópico", [t for t, _ in CURSO[unidade]])
    if st.toggle("Modo projetor (letra maior)", value=True):
        st.markdown("<style>.stMain p, .stMain label {font-size:1.25rem !important}</style>",
                    unsafe_allow_html=True)

st.title(topico)
if topico.startswith("1.1"):
    etapa = st.radio("Etapa da aula", list(ETAPAS), horizontal=True, label_visibility="collapsed")
    st.divider()
    ETAPAS[etapa]()
else:
    st.info("Aula ainda em construção.")
    st.write("**Ideia de interação:** " + dict(CURSO[unidade])[topico])
