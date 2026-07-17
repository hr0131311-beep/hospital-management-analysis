"""Painel executivo -- resumo em linguagem simples dos achados do notebook de
análise (notebook/hospital_analysis.ipynb). Nenhum termo estatístico aparece
no texto voltado ao usuário -- ver README/notebook para os números técnicos.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Painel Executivo — Gestão Hospitalar", page_icon="🏥", layout="wide")

# --- Paleta (mesma paleta validada usada no notebook: ordem categórica fixa + cores de status
# reservadas só para estados reais, nunca reaproveitadas como cor de série) ---
CATEGORICAL = ["#2a78d6", "#008300", "#e87ba4", "#eda100", "#1baf7a", "#eb6834", "#4a3aa7", "#e34948"]
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
GRID = "#e1e0d9"
INK = "#0b0b0b"
SURFACE = "#fcfcfb"

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csv"


@st.cache_data
def load_data():
    names = ["Department", "Room", "Doctor", "Nurse", "Helpers", "Ward", "Bed", "Patients",
              "BedRecords", "RoomRecords", "Appointment", "MedicalRecord", "StaffShift", "SurgeryRecord"]
    tables = {n: pd.read_csv(DATA_DIR / f"{n}.csv") for n in names}
    for n in tables:
        tables[n] = tables[n].drop_duplicates()

    date_cols = {
        "Patients": ["Date_Of_Birth"], "BedRecords": ["admission_Date", "discharge_Date"],
        "RoomRecords": ["admission_Date", "discharge_Date"], "Appointment": ["appointment_Date"],
        "MedicalRecord": ["visit_Date", "next_Visit"], "StaffShift": ["shift_Date"],
        "SurgeryRecord": ["surgery_Date"],
    }
    for t, cols in date_cols.items():
        for c in cols:
            tables[t][c] = pd.to_datetime(tables[t][c], errors="coerce")

    reference_date = max(
        tables["Appointment"]["appointment_Date"].max(),
        tables["SurgeryRecord"]["surgery_Date"].max(),
        tables["BedRecords"]["discharge_Date"].max(),
        tables["RoomRecords"]["discharge_Date"].max(),
        tables["MedicalRecord"]["visit_Date"].max(),
        tables["StaffShift"]["shift_Date"].max(),
    )

    patients = tables["Patients"].copy()
    patients["age"] = (reference_date - patients["Date_Of_Birth"]).dt.days / 365.25

    appt = tables["Appointment"].rename(columns={"appoIntment_Id": "appointment_id"}).copy()
    appt = appt.merge(tables["Doctor"][["doct_Id", "dept_Id"]], on="doct_Id", how="left")
    appt = appt.merge(tables["Department"], on="dept_Id", how="left")
    appt = appt.merge(patients[["patient_Id", "age", "Gender"]], on="patient_Id", how="left")

    bed_adm = tables["BedRecords"].rename(columns={"admission_Id": "admission_id"}).copy()
    bed_adm["stay_type"] = "Leito"
    bed_adm = bed_adm.merge(tables["Bed"], on="bed_No", how="left")
    bed_adm = bed_adm.merge(tables["Ward"][["ward_No", "ward_Name", "dept_Id"]], on="ward_No", how="left")
    bed_adm["care_level"] = bed_adm["ward_Name"]

    room_adm = tables["RoomRecords"].rename(columns={"admisson_ID": "admission_id", "room_no": "room_No"}).copy()
    room_adm["stay_type"] = "Quarto"
    room_adm = room_adm.merge(tables["Room"], on="room_No", how="left")
    room_adm["care_level"] = room_adm["room_Type"]

    keep = ["admission_id", "patient_Id", "admission_Date", "discharge_Date", "amount",
            "mode_of_payment", "stay_type", "care_level", "dept_Id"]
    admissions = pd.concat([bed_adm[keep], room_adm[keep]], ignore_index=True)
    admissions = admissions.merge(tables["Department"], on="dept_Id", how="left")
    admissions["LOS_days"] = (admissions["discharge_Date"] - admissions["admission_Date"]).dt.days
    admissions["care_group"] = np.where(
        admissions["stay_type"] == "Leito",
        np.where(admissions["care_level"].str.upper() == "ICU", "UTI", "Enfermaria"),
        admissions["care_level"],
    )

    surgeries = tables["SurgeryRecord"].copy()
    surgeries = surgeries.merge(
        tables["Doctor"][["doct_Id", "dept_Id"]].rename(columns={"doct_Id": "surgeon_Id"}),
        on="surgeon_Id", how="left",
    )
    surgeries = surgeries.merge(tables["Department"], on="dept_Id", how="left")

    medrecords = tables["MedicalRecord"].copy()
    medrecords = medrecords.merge(tables["Doctor"][["doct_Id", "dept_Id"]], on="doct_Id", how="left")
    medrecords = medrecords.merge(tables["Department"], on="dept_Id", how="left")

    staffing = tables["StaffShift"].copy()

    def _role(r):
        if pd.notna(r["doct_Id"]):
            return "Médicos"
        if pd.notna(r["nurse_Id"]):
            return "Enfermeiros"
        if pd.notna(r["helper_Id"]):
            return "Auxiliares"
        return "?"

    staffing["role"] = staffing.apply(_role, axis=1)
    staffing["staff_id"] = staffing["doct_Id"].combine_first(staffing["nurse_Id"]).combine_first(staffing["helper_Id"])

    return {
        "reference_date": reference_date, "patients": patients, "appointments": appt,
        "admissions": admissions, "surgeries": surgeries, "medrecords": medrecords,
        "staffing": staffing, "raw": tables,
    }


def hbar(labels, values, colors=None, value_suffix="", height=None):
    if colors is None:
        colors = [CATEGORICAL[i % len(CATEGORICAL)] for i in range(len(labels))]
    order = np.argsort(values)
    labels = [labels[i] for i in order]
    values = [values[i] for i in order]
    colors = [colors[i] for i in order]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:,.0f}{value_suffix}" for v in values], textposition="outside",
        hovertemplate="%{y}: %{x:,.0f}" + value_suffix + "<extra></extra>",
        cliponaxis=False,
    ))
    fig.update_layout(
        margin=dict(l=10, r=70, t=10, b=10),
        yaxis=dict(automargin=True),
        xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, showticklabels=False),
        plot_bgcolor=SURFACE, paper_bgcolor="rgba(0,0,0,0)",
        height=height or max(260, 36 * len(labels) + 60),
        showlegend=False, font=dict(color=INK),
    )
    return fig


def status_badge(text, status_key):
    color = STATUS[status_key]
    st.markdown(
        f"""<div style="border-left:6px solid {color}; background:{color}14;
        padding:14px 18px; border-radius:6px; margin-bottom:10px;">
        <span style="font-size:1.05rem;">{text}</span></div>""",
        unsafe_allow_html=True,
    )


data = load_data()
appt = data["appointments"]
adm = data["admissions"]
surg = data["surgeries"]
mr = data["medrecords"]
staff = data["staffing"]
pat = data["patients"]

# ===========================================================================
# CABEÇALHO + AVISO DE ORIGEM DOS DADOS
# ===========================================================================
st.title("🏥 Painel Executivo — Gestão Hospitalar")
st.warning(
    "⚠️ **Estes números vêm de um conjunto de dados de teste/demonstração, não de um hospital "
    "real.** O objetivo deste painel é mostrar como uma análise de dados hospitalares poderia "
    "ser apresentada — não use nenhum número aqui para tomar decisões reais. "
    f"Os dados cobrem um período curto (cerca de 12 meses, até {data['reference_date'].strftime('%d/%m/%Y')}) "
    "e um volume pequeno de registros. Mais detalhes na aba **'Sobre os dados'**.",
    icon="⚠️",
)

# ===========================================================================
# KPIs PRINCIPAIS
# ===========================================================================
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Consultas registradas", f"{len(appt):,}")
k2.metric("Internações registradas", f"{len(adm):,}")
k3.metric("Cirurgias registradas", f"{len(surg):,}")
k4.metric("Tempo médio internado", f"{adm['LOS_days'].mean():.1f} dias")
k5.metric("Equipe ativa em escala", f"{staff['staff_id'].nunique():,} pessoas")

st.divider()

tab_op, tab_pac, tab_risco, tab_dados = st.tabs(
    ["🏥 Operacional", "🧑‍🤝‍🧑 Pacientes", "⚠️ O que dá para prever", "📋 Sobre os dados"]
)

# ===========================================================================
# TAB OPERACIONAL
# ===========================================================================
with tab_op:
    st.subheader("Consultas por status")
    status_order = ["Completed", "Scheduled", "Cancelled", "No-Show"]
    status_labels = {"Completed": "Realizada", "Scheduled": "Agendada (futura)",
                      "Cancelled": "Cancelada", "No-Show": "Paciente não compareceu"}
    status_colors = {"Completed": STATUS["good"], "Scheduled": STATUS["warning"],
                      "Cancelled": STATUS["serious"], "No-Show": STATUS["critical"]}
    counts = appt["appointment_status"].value_counts()
    labels = [status_labels[s] for s in status_order if s in counts.index]
    values = [int(counts[s]) for s in status_order if s in counts.index]
    colors = [status_colors[s] for s in status_order if s in counts.index]
    st.plotly_chart(hbar(labels, values, colors=colors, height=260), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Consultas por departamento (top 10)")
        dc = appt["dept_Name"].value_counts().head(10)
        st.plotly_chart(hbar(dc.index.tolist(), dc.values.tolist()), use_container_width=True)
    with col2:
        st.subheader("Internações por tipo de acomodação")
        cc = adm["care_group"].value_counts()
        st.plotly_chart(hbar(cc.index.tolist(), cc.values.tolist()), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Diagnósticos mais comuns (top 10)")
        dg = mr["diagnosis"].value_counts().head(10)
        st.plotly_chart(hbar(dg.index.tolist(), dg.values.tolist()), use_container_width=True)
    with col4:
        st.subheader("Equipe por função")
        rc = staff.drop_duplicates("staff_id")["role"].value_counts()
        st.plotly_chart(hbar(rc.index.tolist(), rc.values.tolist(), height=260), use_container_width=True)

    st.subheader("Desfecho registrado após cirurgia")
    notes_labels = {"Recovered": "Recuperado", "Stable": "Estável",
                     "Visit next month": "Retorno no próximo mês",
                     "Need special care": "Precisa de cuidado especial",
                     "Transfer to icu": "Transferido para UTI"}
    nc = surg["notes"].value_counts()
    labels_n = [notes_labels.get(k, k) for k in nc.index]
    st.plotly_chart(hbar(labels_n, nc.values.tolist()), use_container_width=True)

# ===========================================================================
# TAB PACIENTES
# ===========================================================================
with tab_pac:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Idade dos pacientes")
        fig = go.Figure(go.Histogram(x=pat["age"], marker_color=CATEGORICAL[0], nbinsx=25))
        fig.update_layout(
            margin=dict(l=10, r=10, t=10, b=10), height=320,
            xaxis=dict(title="Idade (anos)", showgrid=False),
            yaxis=dict(title="Nº de pacientes", showgrid=True, gridcolor=GRID),
            plot_bgcolor=SURFACE, paper_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Sexo dos pacientes")
        gc = pat["Gender"].map({"M": "Masculino", "F": "Feminino"}).value_counts()
        st.plotly_chart(hbar(gc.index.tolist(), gc.values.tolist(), height=220), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Forma de pagamento (consultas)")
        pc = appt["mode_of_payment"].value_counts()
        st.plotly_chart(hbar(pc.index.tolist(), pc.values.tolist(), height=260), use_container_width=True)
    with col4:
        st.subheader("Canal usado na consulta")
        mc = appt["mode_of_appointment"].value_counts()
        chan_labels = {"Online": "Online", "In Person": "Presencial", "Call": "Por telefone"}
        st.plotly_chart(
            hbar([chan_labels.get(k, k) for k in mc.index], mc.values.tolist(), height=220),
            use_container_width=True,
        )

# ===========================================================================
# TAB RISCO / PREVISIBILIDADE (tradução em linguagem simples dos modelos)
# ===========================================================================
with tab_risco:
    st.markdown("### Pergunta 1 — Dá para prever quem vai faltar ou cancelar a consulta?")
    status_badge(
        "❌ <b>Não conseguimos.</b> Testamos usando forma de pagamento, canal da consulta, "
        "idade e sexo do paciente e valor pago — o resultado foi parecido com jogar uma moeda "
        "(cara ou coroa). Repetimos o teste 10 vezes, embaralhando os dados de formas "
        "diferentes, para garantir que não foi coincidência: o resultado se manteve o mesmo.",
        "critical",
    )
    st.caption(
        "Também testamos duas formas diferentes de definir 'consulta não realizada' "
        "(só quem faltou sem avisar vs. quem faltou OU cancelou) — nas duas definições a "
        "conclusão foi a mesma: não conseguimos prever com confiança."
    )

    st.markdown("### Pergunta 2 — O que mais pesa no valor final de uma internação?")
    status_badge(
        "✅ <b>Conseguimos apontar dois fatores com confiança:</b> quantos dias o paciente "
        "ficou internado, e o tipo de acomodação usada (UTI, enfermaria ou tipo de quarto). "
        "Forma de pagamento e idade do paciente <b>não</b> fizeram diferença perceptível no valor.",
        "good",
    )
    st.caption(
        "Testamos também um método mais sofisticado de previsão para conferir esse resultado — "
        "ele confirmou a mesma conclusão, o que reforça que os dois fatores acima são "
        "realmente os que mais pesam no valor final, dentro deste conjunto de dados."
    )

    st.markdown("### Pergunta 3 — A forma de pagamento escolhida depende do perfil do paciente?")
    status_badge(
        "❌ <b>Não, praticamente nada explica a forma de pagamento escolhida</b> entre as "
        "variáveis disponíveis (canal da consulta, idade, sexo, valor pago). Parece ser uma "
        "escolha pessoal do paciente, não algo ligado ao perfil dele.",
        "critical",
    )

    st.markdown("### Pergunta 4 — Dá para prever a gravidade do desfecho de uma cirurgia?")
    status_badge(
        "❌ <b>Não com os dados disponíveis.</b> Idade e sexo do paciente não se mostraram "
        "ligados à gravidade do desfecho registrado após a cirurgia.",
        "critical",
    )

    st.info(
        "💡 Depois de juntar todos os testes feitos nesta análise e aplicar uma correção "
        "estatística rigorosa (para evitar 'achar padrão' só por acaso quando se testa muita "
        "coisa de uma vez), a maioria dos resultados marcados como confiáveis aqui continuou "
        "confiável. Os detalhes técnicos completos estão no notebook que acompanha este painel.",
        icon="💡",
    )

# ===========================================================================
# TAB SOBRE OS DADOS
# ===========================================================================
with tab_dados:
    st.markdown("### ⚠️ Leia isto antes de usar qualquer número deste painel")
    st.error(
        "Este painel resume um conjunto de dados **de teste (sintético)**, criado para "
        "praticar análise de dados — **não é a exportação de um hospital real.** Isso significa:\n\n"
        "- Os padrões encontrados podem ser só coincidência do processo que gerou os dados, "
        "não um comportamento real de pacientes ou da equipe.\n"
        "- O volume de dados é pequeno (a maior tabela tem 3 mil registros) e o período "
        "coberto é curto (cerca de 12 meses) — não dá para falar em sazonalidade "
        "('mês de pico', 'época do ano') com esse volume.\n"
        "- Nenhum número deste painel deve embasar decisão real de precificação, "
        "escala de equipe ou política clínica.",
        icon="🚫",
    )

    st.markdown("### Tamanho de cada tabela original")
    sizes = {name: len(df) for name, df in data["raw"].items()}
    size_df = pd.DataFrame({"Tabela": list(sizes.keys()), "Nº de registros": list(sizes.values())})
    st.dataframe(size_df, use_container_width=True, hide_index=True)

    st.markdown("### Como esta análise foi feita (resumo, sem jargão)")
    st.markdown(
        "1. **Limpamos os dados** — removemos duplicados, corrigimos formatação de texto e "
        "conferimos se os números batiam entre as diferentes tabelas.\n"
        "2. **Descrevemos cada setor do hospital** — quantas consultas, internações e "
        "cirurgias, e como elas se distribuem por departamento, tipo de acomodação, forma de "
        "pagamento etc.\n"
        "3. **Testamos se as diferenças encontradas eram reais ou coincidência** — comparamos "
        "grupos (ex.: valor pago por departamento) e conferimos se a diferença era grande o "
        "suficiente para não ser só acaso.\n"
        "4. **Construímos modelos para tentar prever comportamentos** (quem falta à consulta, "
        "qual o valor de uma internação, etc.) e comparamos o resultado desses modelos com o "
        "método mais simples possível (chutar a opção mais comum) — só chamamos um resultado "
        "de 'confiável' quando ele superou claramente esse chute simples, inclusive depois de "
        "repetir o teste várias vezes com amostras diferentes.\n"
        "5. **Juntamos todos os testes de significância feitos e aplicamos uma correção "
        "estatística** para não superestimar quantos achados são realmente confiáveis quando "
        "se testa muita coisa ao mesmo tempo.\n\n"
        "O notebook técnico completo (`notebook/hospital_analysis.ipynb`) documenta cada "
        "etapa com os números, testes e gráficos detalhados por trás das frases deste painel."
    )

    st.caption(
        f"Data de referência usada para calcular idade e tempos de internação: "
        f"{data['reference_date'].strftime('%d/%m/%Y')} (a data mais recente encontrada nos "
        "próprios dados, não a data de hoje — assim os números não mudam dependendo de quando "
        "este painel é aberto)."
    )
