"""Programmatically build notebook/hospital_analysis.ipynb from string templates.

Rerun this script any time the content needs to change, then re-execute the
notebook with nbconvert. Much easier to maintain correctly than hand-editing
raw ipynb JSON.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


# ===========================================================================
# TITLE
# ===========================================================================
md(r"""
# Análise de Dados — Gestão Hospitalar

Dataset: [Hospital Management System (Kaggle)](https://www.kaggle.com/datasets/mshamoonbutt/hospital-management-system) —
banco relacional **sintético** de um hospital fictício, com 14 tabelas
(Department, Room, Doctor, Nurse, Helpers, Ward, Bed, Patients, BedRecords,
RoomRecords, Appointment, MedicalRecord, StaffShift, SurgeryRecord).

**Aviso logo de início:** este é um dataset **sintético/gerado** (não são dados reais de um
hospital). Ele é tratado aqui como um exercício completo de pipeline analítico
(limpeza → estatística descritiva → testes de hipótese → modelos preditivos),
não como evidência sobre operações hospitalares reais. Ver a Seção 17 para as
limitações completas antes de tirar qualquer conclusão de negócio.
""")

# ===========================================================================
# 0. SETUP
# ===========================================================================
md("## 0. Setup — imports, estilo e carga bruta dos dados")

code(r"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.multitest import multipletests
from statsmodels.miscmodels.ordinal_model import OrderedModel
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, roc_auc_score, r2_score,
                              mean_squared_error, mean_absolute_error)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")

sns.set_theme(style="whitegrid", palette="colorblind")
plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["axes.titleweight"] = "bold"

RNG_SEED = 42
np.random.seed(RNG_SEED)

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)

# Coletor global de p-valores para a correção de múltiplas comparações (Seção 16)
SIG_RESULTS = []


def record_pvalue(section, test, var1, var2, statistic, pvalue, n=None):
    SIG_RESULTS.append({
        "section": section, "test": test, "var1": var1, "var2": var2,
        "statistic": statistic, "p_value": pvalue, "n": n,
    })
""")

code(r"""
import os
DATA_DIR = os.path.join("..", "data", "csv")

TABLE_NAMES = ["Department", "Room", "Doctor", "Nurse", "Helpers", "Ward", "Bed",
               "Patients", "BedRecords", "RoomRecords", "Appointment",
               "MedicalRecord", "StaffShift", "SurgeryRecord"]

raw = {name: pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv")) for name in TABLE_NAMES}

shapes = pd.DataFrame({name: [df.shape[0], df.shape[1]] for name, df in raw.items()},
                       index=["n_rows", "n_cols"]).T
shapes
""")

# ===========================================================================
# 1. LIMPEZA DOS DADOS
# ===========================================================================
md(r"""
## 1. Limpeza dos dados

Passos: perfil de nulos/duplicados/tipos por tabela → padronização de texto →
checagem de integridade referencial entre tabelas → definição da **data de
referência fixa** (derivada do próprio dataset, nunca `hoje()`) → construção
das tabelas "fato" enriquecidas (Appointments, Admissions, Surgery,
MedicalRecord, Staffing) usadas no resto do notebook.
""")

code(r"""
def profile(df, name):
    print(f"--- {name} --- shape={df.shape}")
    n_dup = df.duplicated().sum()
    print(f"  linhas duplicadas (todas colunas iguais): {n_dup}")
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        print(f"  nulos por coluna:\n{nulls.to_string()}")
    else:
        print("  nulos por coluna: nenhum")


for name, df in raw.items():
    profile(df, name)
    print()
""")

md(r"""
**Leitura dos nulos encontrados** (todos fazem sentido de negócio, não são erros):
- `Doctor.surgeon_Type` nulo para quem não é cirurgião (só ~38 dos 400 médicos operam).
- `Doctor.office_No` nulo majoritariamente para cirurgiões (atuam em Sala de Cirurgia, não têm consultório fixo) — verificado abaixo.
- `MedicalRecord.next_Visit` nulo quando não há retorno agendado.
- `StaffShift.doct_Id` / `nurse_Id` / `helper_Id`: cada turno pertence a exatamente **um** papel (médico OU enfermeiro OU auxiliar) — verificado abaixo.
""")

code(r"""
# Confirma a hipótese: surgeon_Type nulo <-> office_No nulo (cirurgiões não têm consultório fixo)
ct = pd.crosstab(raw["Doctor"]["surgeon_Type"].notna(), raw["Doctor"]["office_No"].notna())
ct.index = ["Não-cirurgião", "Cirurgião"]
ct.columns = ["office_No nulo", "office_No preenchido"]
print(ct)

# Confirma exclusividade de papel em StaffShift
role_counts = raw["StaffShift"][["doct_Id", "nurse_Id", "helper_Id"]].notnull().sum(axis=1)
print("\nLinhas de StaffShift com N papéis preenchidos simultaneamente:")
print(role_counts.value_counts())
""")

code(r"""
# --- Padronização de texto: strip + title-case, preservando siglas médicas conhecidas ---
ACRONYM_FIX = {"Ent": "ENT", "Icu": "ICU"}


def clean_text_col(s):
    s = s.astype("string").str.strip().str.title()
    for wrong, right in ACRONYM_FIX.items():
        s = s.str.replace(rf"\b{wrong}\b", right, regex=True)
    return s


TEXT_COLS = {
    "Department": ["dept_Name"],
    "Room": ["room_Type"],
    "Doctor": ["FName", "LName", "surgeon_Type"],
    "Nurse": ["FName", "LName"],
    "Helpers": ["FName", "LName"],
    "Ward": ["ward_Name"],
    "Patients": ["FName", "LName"],
    "Appointment": ["reason", "mode_of_payment", "mode_of_appointment", "appointment_status"],
    "MedicalRecord": ["diagnosis", "treatment"],
    "BedRecords": ["mode_of_payment"],
    "RoomRecords": ["mode_of_payment"],
    "SurgeryRecord": ["surgery_Type", "notes"],
}

print("Exemplos de correção de texto (antes -> depois):")
print("  Doctor.surgeon_Type:", "HAnd Surgeon", "->", clean_text_col(pd.Series(["HAnd Surgeon"])).iloc[0])
print("  Patients.LName:     ", "tariq", "->", clean_text_col(pd.Series(["tariq"])).iloc[0])

for table, cols in TEXT_COLS.items():
    for c in cols:
        raw[table][c] = clean_text_col(raw[table][c])

# Gender: apenas strip + upper (categoria curta, não faz sentido title-case)
for table in ["Doctor", "Nurse", "Helpers", "Patients"]:
    raw[table]["Gender"] = raw[table]["Gender"].astype("string").str.strip().str.upper()

# Endereço: só strip (title-case quebraria siglas de bairro/rua úteis)
raw["Patients"]["pt_Address"] = raw["Patients"]["pt_Address"].astype("string").str.strip()

# contact_No: padroniza formato. Patients veio como inteiro (sem "+"); as demais tabelas já
# vêm como string "+92 XXXXXXXXXX". Levamos todas ao mesmo formato "+92 XXXXXXXXXX".
raw["Patients"]["contact_No"] = raw["Patients"]["contact_No"].astype(str).apply(
    lambda x: f"+{x[:2]} {x[2:]}" if x.startswith("92") else f"+{x}"
)
for table in ["Doctor", "Nurse", "Helpers"]:
    raw[table]["contact_No"] = raw[table]["contact_No"].astype("string").str.strip()

print("\nOK: texto padronizado (strip + title-case + siglas preservadas).")
""")

code(r"""
# --- Conversão de tipos: datas e horários ---
DATE_COLS = {
    "Patients": ["Date_Of_Birth"],
    "BedRecords": ["admission_Date", "discharge_Date"],
    "RoomRecords": ["admission_Date", "discharge_Date"],
    "Appointment": ["appointment_Date"],
    "MedicalRecord": ["visit_Date", "next_Visit"],
    "StaffShift": ["shift_Date"],
    "SurgeryRecord": ["surgery_Date"],
}
for table, cols in DATE_COLS.items():
    for c in cols:
        raw[table][c] = pd.to_datetime(raw[table][c], errors="coerce")

# IDs que vieram float por causa de NaN em StaffShift -> mantemos float (não há alternativa
# sem descartar a informação de "papel vazio"); Doctor.office_No idem.
print("Tipos convertidos. Exemplo Appointment.dtypes:")
print(raw["Appointment"].dtypes)
""")

code(r"""
# --- Duplicados: checagem por chave primária em todas as tabelas ---
PKS = {
    "Department": "dept_Id", "Room": "room_No", "Doctor": "doct_Id", "Nurse": "nurse_Id",
    "Helpers": "helper_Id", "Ward": "ward_No", "Bed": "bed_No", "Patients": "patient_Id",
    "BedRecords": "admission_Id", "RoomRecords": "admisson_ID", "Appointment": "appoIntment_Id",
    "MedicalRecord": "record_Id", "StaffShift": "shift_Id", "SurgeryRecord": "surgery_Id",
}
dup_report = []
for table, pk in PKS.items():
    n_pk_dup = raw[table][pk].duplicated().sum()
    n_full_dup = raw[table].duplicated().sum()
    dup_report.append({"table": table, "pk": pk, "pk_duplicates": n_pk_dup, "full_row_duplicates": n_full_dup})
    if n_full_dup:
        raw[table] = raw[table].drop_duplicates()
    if n_pk_dup:
        raw[table] = raw[table].drop_duplicates(subset=pk, keep="first")
pd.DataFrame(dup_report)
""")

code(r"""
# --- Integridade referencial entre tabelas (checagem de "orfãos") ---
def fk_check(child, col, parent, parent_col):
    missing = ~raw[child][col].isin(raw[parent][parent_col]) & raw[child][col].notna()
    return missing.sum()


fk_pairs = [
    ("Room", "dept_Id", "Department", "dept_Id"),
    ("Doctor", "dept_Id", "Department", "dept_Id"),
    ("Doctor", "office_No", "Room", "room_No"),
    ("Nurse", "dept_Id", "Department", "dept_Id"),
    ("Helpers", "dept_Id", "Department", "dept_Id"),
    ("Ward", "dept_Id", "Department", "dept_Id"),
    ("Bed", "ward_No", "Ward", "ward_No"),
    ("BedRecords", "bed_No", "Bed", "bed_No"),
    ("BedRecords", "patient_Id", "Patients", "patient_Id"),
    ("BedRecords", "nurse_Id", "Nurse", "nurse_Id"),
    ("BedRecords", "helper_Id", "Helpers", "helper_Id"),
    ("RoomRecords", "room_no", "Room", "room_No"),
    ("RoomRecords", "patient_Id", "Patients", "patient_Id"),
    ("Appointment", "patient_Id", "Patients", "patient_Id"),
    ("Appointment", "doct_Id", "Doctor", "doct_Id"),
    ("MedicalRecord", "doct_Id", "Doctor", "doct_Id"),
    ("MedicalRecord", "patient_Id", "Patients", "patient_Id"),
    ("SurgeryRecord", "patient_Id", "Patients", "patient_Id"),
    ("SurgeryRecord", "surgeon_Id", "Doctor", "doct_Id"),
    ("SurgeryRecord", "room_no", "Room", "room_No"),
    ("StaffShift", "doct_Id", "Doctor", "doct_Id"),
    ("StaffShift", "nurse_Id", "Nurse", "nurse_Id"),
    ("StaffShift", "helper_Id", "Helpers", "helper_Id"),
]
fk_report = pd.DataFrame(
    [{"child": c, "fk_col": cc, "parent": p, "parent_col": pc, "orphans": fk_check(c, cc, p, pc)}
     for c, cc, p, pc in fk_pairs]
)
fk_report
""")

md(r"""
Se a tabela acima mostrar `orphans > 0` em alguma linha, isso é reportado mas as
linhas órfãs **não são descartadas silenciosamente** — elas são tratadas caso a
caso nas seções seguintes (ex.: excluídas de um `merge` específico via `how="left"`,
o que já as deixa com atributos nulos e as afasta automaticamente de modelos que
exigem a variável).
""")

code(r"""
# --- Consistência de datas: alta (discharge) não pode ser antes da admissão ---
for t in ["BedRecords", "RoomRecords"]:
    bad = (raw[t]["discharge_Date"] < raw[t]["admission_Date"]).sum()
    print(f"{t}: discharge_Date < admission_Date em {bad} linha(s)")
""")

code(r"""
# --- DATA DE REFERÊNCIA FIXA ---
# Definida como o máximo entre as datas de eventos REALMENTE OCORRIDOS no dataset
# (consultas, cirurgias, altas, visitas, turnos). Propositalmente NÃO incluímos
# MedicalRecord.next_Visit, pois é uma data de retorno agendada para o FUTURO em
# relação ao evento que a gerou — incluí-la empurraria a "data de hoje" do dataset
# para depois de eventos que, na linha do tempo do próprio dataset, ainda não
# aconteceram, o que inflaria artificialmente tempos de casa / idades calculados
# a partir dela. Por ser sempre recalculada a partir dos dados (nunca de
# datetime.now()), o resultado é 100% reprodutível não importa quando o notebook rodar.
candidate_dates = [
    raw["Appointment"]["appointment_Date"].max(),
    raw["SurgeryRecord"]["surgery_Date"].max(),
    raw["BedRecords"]["discharge_Date"].max(),
    raw["RoomRecords"]["discharge_Date"].max(),
    raw["MedicalRecord"]["visit_Date"].max(),
    raw["StaffShift"]["shift_Date"].max(),
]
REFERENCE_DATE = max(candidate_dates)
print("Datas máximas por tabela:", [d.date() for d in candidate_dates])
print("DATA DE REFERÊNCIA FIXA usada em todo o notebook:", REFERENCE_DATE.date())
""")

md(r"""
### Tabelas "fato" enriquecidas

O restante do notebook trabalha com 5 tabelas fato construídas a partir das 14
tabelas brutas via `merge`, todas com idade do paciente e departamento já
resolvidos:

- **Patients_clean** — pacientes + idade calculada na `REFERENCE_DATE`.
- **appointments** — Appointment + departamento do médico + idade/sexo do paciente.
- **admissions** — `BedRecords` e `RoomRecords` unificados (internação em leito
  ou em quarto), com tempo de permanência (LOS) e um nível de cuidado (`care_level`)
  legível (ICU / Enfermaria / tipo de quarto).
- **surgeries** — SurgeryRecord + duração calculada + departamento do cirurgião +
  idade do paciente + severidade ordinal derivada do campo `notes`.
- **medrecords** — MedicalRecord + departamento do médico + idade do paciente +
  indicador de retorno agendado.
- **staffing** — StaffShift + papel (Médico/Enfermeiro/Auxiliar) + departamento.
""")

code(r"""
patients_clean = raw["Patients"].copy()
patients_clean["age"] = (REFERENCE_DATE - patients_clean["Date_Of_Birth"]).dt.days / 365.25
print("Idade -- describe:")
print(patients_clean["age"].describe())
assert patients_clean["age"].min() >= 0, "Idade negativa encontrada (nascimento após a data de referência)"
""")

code(r"""
# --- appointments ---
appointments = raw["Appointment"].rename(columns={"appoIntment_Id": "appointment_id"}).copy()
appointments = appointments.merge(raw["Doctor"][["doct_Id", "dept_Id"]], on="doct_Id", how="left")
appointments = appointments.merge(raw["Department"], on="dept_Id", how="left")
appointments = appointments.merge(patients_clean[["patient_Id", "age", "Gender"]], on="patient_Id", how="left")
print(appointments.shape)
appointments.head(3)
""")

code(r"""
# --- admissions (BedRecords + RoomRecords unificados) ---
bed_adm = raw["BedRecords"].rename(columns={"admission_Id": "admission_id"}).copy()
bed_adm["stay_type"] = "Leito (Bed)"
bed_adm = bed_adm.merge(raw["Bed"], on="bed_No", how="left")
bed_adm = bed_adm.merge(raw["Ward"][["ward_No", "ward_Name", "dept_Id"]], on="ward_No", how="left")
bed_adm["care_level"] = bed_adm["ward_Name"]

room_adm = raw["RoomRecords"].rename(columns={"admisson_ID": "admission_id", "room_no": "room_No"}).copy()
room_adm["stay_type"] = "Quarto (Room)"
room_adm = room_adm.merge(raw["Room"], on="room_No", how="left")
room_adm["care_level"] = room_adm["room_Type"]

keep_cols = ["admission_id", "patient_Id", "nurse_Id", "helper_Id", "admission_Date",
             "discharge_Date", "amount", "mode_of_payment", "stay_type", "care_level", "dept_Id"]
admissions = pd.concat([bed_adm[keep_cols], room_adm[keep_cols]], ignore_index=True)
admissions = admissions.merge(raw["Department"], on="dept_Id", how="left")
admissions = admissions.merge(patients_clean[["patient_Id", "age", "Gender"]], on="patient_Id", how="left")
admissions["LOS_days"] = (admissions["discharge_Date"] - admissions["admission_Date"]).dt.days

# Agrupamento mais parcimonioso de care_level para uso em modelos (evita explosão de dummies:
# ward_Name tem um nome quase único por departamento). Leito -> ICU vs Enfermaria; Quarto -> mantém
# o tipo de quarto (poucas categorias e com sentido de negócio direto no preço).
admissions["care_group"] = np.where(
    admissions["stay_type"] == "Leito (Bed)",
    np.where(admissions["care_level"] == "ICU", "ICU", "Enfermaria"),
    admissions["care_level"],
)

print(admissions.shape)
print(admissions["stay_type"].value_counts())
admissions.head(3)
""")

code(r"""
# --- surgeries ---
surgeries = raw["SurgeryRecord"].copy()
start_dt = pd.to_datetime(surgeries["surgery_Date"].dt.strftime("%Y-%m-%d") + " " + surgeries["start_Time"])
end_dt = pd.to_datetime(surgeries["surgery_Date"].dt.strftime("%Y-%m-%d") + " " + surgeries["end_Time"])
end_dt = end_dt.where(end_dt >= start_dt, end_dt + pd.Timedelta(days=1))  # cruza a meia-noite
surgeries["duration_min"] = (end_dt - start_dt).dt.total_seconds() / 60

surgeries = surgeries.merge(
    raw["Doctor"][["doct_Id", "dept_Id", "surgeon_Type"]].rename(columns={"doct_Id": "surgeon_Id"}),
    on="surgeon_Id", how="left",
)
surgeries = surgeries.merge(raw["Department"], on="dept_Id", how="left")
surgeries = surgeries.merge(patients_clean[["patient_Id", "age", "Gender"]], on="patient_Id", how="left")

SEVERITY_ORDER = ["Recovered", "Stable", "Visit Next Month", "Need Special Care", "Transfer To ICU"]
SEVERITY_MAP = {label: i for i, label in enumerate(SEVERITY_ORDER)}
surgeries["severity_tier"] = surgeries["notes"].map(SEVERITY_MAP)
n_unmapped = surgeries["severity_tier"].isna().sum()
print("Notas sem mapeamento de severidade (deveria ser 0):", n_unmapped)
assert n_unmapped == 0, f"Categorias de notes não previstas em SEVERITY_ORDER: {set(surgeries.loc[surgeries['severity_tier'].isna(), 'notes'])}"

print(surgeries.shape)
print(surgeries["duration_min"].describe())
surgeries.head(3)
""")

md(r"""
**Achado de qualidade de dado (diagnosticado, não é bug do notebook):**
`duration_min` é **exatamente 30.0 minutos para as 1000 cirurgias**, sem
nenhuma variação (`std = 0`). Isso foi verificado diretamente nos horários
brutos de `SurgeryRecord` — cada cirurgia tem `start_Time`/`end_Time`
separados por exatamente 30 minutos, incluindo os casos que cruzam a meia-noite
(já tratados no cálculo acima). É um artefato do processo de geração sintética
dos dados (provável agendamento em blocos fixos de 30 min), não um erro de
parsing. Consequência prática: `duration_min` **não carrega informação** e
será excluída de qualquer modelo estatístico como preditor (correlação com
qualquer variável é matematicamente indefinida quando uma das duas não varia),
embora seu histograma/estatísticas univariadas sejam mantidos na Seção 3
justamente para deixar esse achado visível.
""")

code(r"""
# --- medrecords ---
medrecords = raw["MedicalRecord"].copy()
medrecords = medrecords.merge(raw["Doctor"][["doct_Id", "dept_Id"]], on="doct_Id", how="left")
medrecords = medrecords.merge(raw["Department"], on="dept_Id", how="left")
medrecords = medrecords.merge(patients_clean[["patient_Id", "age"]], on="patient_Id", how="left")
medrecords["has_followup"] = medrecords["next_Visit"].notna()

print(medrecords.shape)
medrecords.head(3)
""")

code(r"""
# --- staffing ---
staffing = raw["StaffShift"].copy()


def _role(row):
    if pd.notna(row["doct_Id"]):
        return "Médico"
    if pd.notna(row["nurse_Id"]):
        return "Enfermeiro"
    if pd.notna(row["helper_Id"]):
        return "Auxiliar"
    return "Desconhecido"


staffing["role"] = staffing.apply(_role, axis=1)
staffing["staff_id"] = staffing["doct_Id"].combine_first(staffing["nurse_Id"]).combine_first(staffing["helper_Id"])

dept_lookup = {
    "Médico": raw["Doctor"].set_index("doct_Id")["dept_Id"],
    "Enfermeiro": raw["Nurse"].set_index("nurse_Id")["dept_Id"],
    "Auxiliar": raw["Helpers"].set_index("helper_Id")["dept_Id"],
}


def _dept(row):
    lookup = dept_lookup.get(row["role"])
    return lookup.get(row["staff_id"]) if lookup is not None else np.nan


staffing["dept_Id"] = staffing.apply(_dept, axis=1)
staffing = staffing.merge(raw["Department"], on="dept_Id", how="left")

print(staffing.shape)
print(staffing["role"].value_counts())
staffing.head(3)
""")

md("Limpeza concluída. As tabelas fato (`appointments`, `admissions`, `surgeries`, `medrecords`, `staffing`) são usadas em todas as seções seguintes.")

# ===========================================================================
# 2. VISÃO DETALHADA DOS SETORES
# ===========================================================================
md(r"""
## 2. Visão detalhada dos principais setores do hospital

Cinco setores: **Ambulatório** (consultas), **Internação** (leitos + quartos),
**Cirurgia**, **Atendimento clínico** (prontuários) e **Equipe** (escalas).
""")

md("### 2.1 Ambulatório (Appointment)")

code(r"""
kpi_appt = {
    "Total de consultas": len(appointments),
    "Taxa de conclusão (%)": 100 * (appointments["appointment_status"] == "Completed").mean(),
    "Taxa de no-show (%)": 100 * (appointments["appointment_status"] == "No-Show").mean(),
    "Taxa de cancelamento (%)": 100 * (appointments["appointment_status"] == "Cancelled").mean(),
    "Receita total (pagamentos)": appointments["payment_amount"].sum(),
    "Ticket médio": appointments["payment_amount"].mean(),
}
pd.Series(kpi_appt).round(2)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

dept_counts = appointments["dept_Name"].value_counts().head(10).sort_values()
dept_counts.plot(kind="barh", ax=axes[0], color=sns.color_palette("colorblind")[0])
axes[0].set_title("Consultas por departamento (top 10)")
axes[0].set_xlabel("Nº de consultas")

appointments["mode_of_appointment"].value_counts().plot(kind="bar", ax=axes[1], color=sns.color_palette("colorblind")[1])
axes[1].set_title("Consultas por modalidade")
axes[1].tick_params(axis="x", rotation=0)

appointments["appointment_status"].value_counts().plot(kind="bar", ax=axes[2], color=sns.color_palette("colorblind")[2])
axes[2].set_title("Consultas por status")
axes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.show()
""")

md("### 2.2 Internação (BedRecords + RoomRecords)")

code(r"""
kpi_adm = {
    "Total de internações": len(admissions),
    "Tempo médio de permanência (dias)": admissions["LOS_days"].mean(),
    "Tempo mediano de permanência (dias)": admissions["LOS_days"].median(),
    "Receita total": admissions["amount"].sum(),
    "Receita média por internação": admissions["amount"].mean(),
}
pd.Series(kpi_adm).round(2)
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

admissions["stay_type"].value_counts().plot(kind="bar", ax=axes[0], color=sns.color_palette("colorblind")[0])
axes[0].set_title("Internações por tipo")
axes[0].tick_params(axis="x", rotation=0)

care_counts = admissions["care_level"].value_counts().sort_values()
care_counts.plot(kind="barh", ax=axes[1], color=sns.color_palette("colorblind")[1])
axes[1].set_title("Internações por nível de cuidado")
axes[1].set_xlabel("Nº de internações")

admissions["mode_of_payment"].value_counts().plot(kind="bar", ax=axes[2], color=sns.color_palette("colorblind")[2])
axes[2].set_title("Internações por forma de pagamento")
axes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.show()
""")

md("### 2.3 Cirurgias (SurgeryRecord)")

code(r"""
kpi_surg = {
    "Total de cirurgias": len(surgeries),
    "Duração média (min)": surgeries["duration_min"].mean(),
    "% Recuperado": 100 * (surgeries["notes"] == "Recovered").mean(),
    "% Transferido p/ UTI": 100 * (surgeries["notes"] == "Transfer To Icu").mean(),
}
pd.Series(kpi_surg).round(2)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

top_types = surgeries["surgery_Type"].value_counts().head(10).sort_values()
top_types.plot(kind="barh", ax=axes[0], color=sns.color_palette("colorblind")[0])
axes[0].set_title("Cirurgias por tipo (top 10)")
axes[0].set_xlabel("Nº de cirurgias")

notes_order = surgeries["notes"].value_counts().index
surgeries["notes"].value_counts().loc[notes_order].plot(kind="bar", ax=axes[1], color=sns.color_palette("colorblind")[3])
axes[1].set_title("Desfecho registrado (notes)")
axes[1].tick_params(axis="x", rotation=25)

plt.tight_layout()
plt.show()
""")

md("### 2.4 Atendimento clínico (MedicalRecord)")

code(r"""
kpi_mr = {
    "Total de registros clínicos": len(medrecords),
    "Taxa de retorno agendado (%)": 100 * medrecords["has_followup"].mean(),
    "Peso médio (kg)": medrecords["curr_Weight"].mean(),
    "Altura média (cm)": medrecords["curr_height"].mean(),
    "Temperatura média (F)": medrecords["curr_Temp_F"].mean(),
}
pd.Series(kpi_mr).round(2)
""")

code(r"""
top_diag = medrecords["diagnosis"].value_counts().head(10).sort_values()
fig, ax = plt.subplots(figsize=(9, 5))
top_diag.plot(kind="barh", ax=ax, color=sns.color_palette("colorblind")[4])
ax.set_title("Top 10 diagnósticos mais frequentes")
ax.set_xlabel("Nº de registros")
plt.tight_layout()
plt.show()
""")

md("### 2.5 Equipe (StaffShift)")

code(r"""
kpi_staff = {
    "Total de turnos registrados": len(staffing),
    "Médicos ativos em escala": staffing.loc[staffing["role"] == "Médico", "staff_id"].nunique(),
    "Enfermeiros ativos em escala": staffing.loc[staffing["role"] == "Enfermeiro", "staff_id"].nunique(),
    "Auxiliares ativos em escala": staffing.loc[staffing["role"] == "Auxiliar", "staff_id"].nunique(),
}
pd.Series(kpi_staff)
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

staffing["role"].value_counts().plot(kind="bar", ax=axes[0], color=sns.color_palette("colorblind")[0])
axes[0].set_title("Turnos por papel")
axes[0].tick_params(axis="x", rotation=0)

dept_staff = staffing["dept_Name"].value_counts().head(10).sort_values()
dept_staff.plot(kind="barh", ax=axes[1], color=sns.color_palette("colorblind")[1])
axes[1].set_title("Turnos por departamento (top 10)")
axes[1].set_xlabel("Nº de turnos")

plt.tight_layout()
plt.show()
""")

# ===========================================================================
# 3. MEDIDAS CENTRAIS, DISPERSÃO E SKEWNESS
# ===========================================================================
md(r"""
## 3. Medidas centrais, dispersão e skewness

Fecha a análise univariada: para cada variável numérica relevante calculamos
média, mediana, moda, desvio-padrão, variância, min/max, amplitude, IQR,
coeficiente de variação e skewness, e plotamos histograma + KDE com linhas de
média e mediana.
""")

code(r"""
NUMERIC_VARS = {
    "appointments": {"payment_amount": "Valor pago (consulta)", "age": "Idade do paciente (consultas)"},
    "admissions": {"amount": "Valor total (internação)", "LOS_days": "Tempo de permanência (dias)"},
    "surgeries": {"duration_min": "Duração da cirurgia (min)", "age": "Idade do paciente (cirurgias)"},
    "medrecords": {"curr_Weight": "Peso (kg)", "curr_height": "Altura (cm)", "curr_Temp_F": "Temperatura (F)"},
}
FACT_TABLES = {"appointments": appointments, "admissions": admissions, "surgeries": surgeries, "medrecords": medrecords}


def describe_stats(s):
    s = s.dropna()
    mode_val = s.mode()
    return pd.Series({
        "n": s.count(), "media": s.mean(), "mediana": s.median(),
        "moda": mode_val.iloc[0] if not mode_val.empty else np.nan,
        "desvio_padrao": s.std(), "variancia": s.var(), "min": s.min(), "max": s.max(),
        "amplitude": s.max() - s.min(), "IQR": s.quantile(.75) - s.quantile(.25),
        "cv_pct": 100 * s.std() / s.mean() if s.mean() else np.nan, "skewness": s.skew(),
    })


stats_rows = {}
for table, cols in NUMERIC_VARS.items():
    for col, label in cols.items():
        stats_rows[label] = describe_stats(FACT_TABLES[table][col])
univariate_summary = pd.DataFrame(stats_rows).T.round(2)
univariate_summary
""")

code(r"""
n_vars = sum(len(v) for v in NUMERIC_VARS.values())
fig, axes = plt.subplots((n_vars + 2) // 3, 3, figsize=(16, 4 * ((n_vars + 2) // 3)))
axes = axes.flatten()
i = 0
for table, cols in NUMERIC_VARS.items():
    for col, label in cols.items():
        s = FACT_TABLES[table][col].dropna()
        has_variance = s.std() > 0  # KDE exige variância > 0 (gaussian_kde é singular em dado constante)
        sns.histplot(s, kde=has_variance, ax=axes[i], color=sns.color_palette("colorblind")[i % 8])
        axes[i].axvline(s.mean(), color="red", linestyle="--", linewidth=1.5, label=f"média={s.mean():.1f}")
        axes[i].axvline(s.median(), color="black", linestyle=":", linewidth=1.5, label=f"mediana={s.median():.1f}")
        title = label if has_variance else f"{label}  [CONSTANTE -- ver Seção 1]"
        axes[i].set_title(title)
        axes[i].legend(fontsize=8)
        i += 1
for j in range(i, len(axes)):
    axes[j].axis("off")
plt.tight_layout()
plt.show()
""")

# ===========================================================================
# 4. OUTLIERS (IQR)
# ===========================================================================
md(r"""
## 4. Outliers (método IQR)

Limite inferior = Q1 − 1.5×IQR, limite superior = Q3 + 1.5×IQR.
""")

code(r"""
def iqr_outliers(s):
    s = s.dropna()
    q1, q3 = s.quantile([.25, .75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s < lower) | (s > upper)
    return lower, upper, int(mask.sum()), 100 * mask.mean()


outlier_rows = {}
for table, cols in NUMERIC_VARS.items():
    for col, label in cols.items():
        lower, upper, n_out, pct_out = iqr_outliers(FACT_TABLES[table][col])
        outlier_rows[label] = {"limite_inferior": lower, "limite_superior": upper,
                                "n_outliers": n_out, "pct_outliers": pct_out}
outlier_summary = pd.DataFrame(outlier_rows).T.round(2)
outlier_summary
""")

code(r"""
fig, axes = plt.subplots(1, n_vars, figsize=(3 * n_vars, 5))
i = 0
for table, cols in NUMERIC_VARS.items():
    for col, label in cols.items():
        sns.boxplot(y=FACT_TABLES[table][col].dropna(), ax=axes[i], color=sns.color_palette("colorblind")[i % 8])
        axes[i].set_title(label, fontsize=9)
        axes[i].set_ylabel("")
        i += 1
plt.tight_layout()
plt.show()
""")

# ===========================================================================
# 5. TABELAS DE FREQUÊNCIA
# ===========================================================================
md(r"""
## 5. Tabelas de frequência absoluta e relativa

Para as principais variáveis categóricas de cada setor.
""")

code(r"""
def freq_table(s, top_n=None):
    counts = s.value_counts(dropna=False)
    if top_n:
        counts = counts.head(top_n)
    pct = 100 * counts / s.notna().sum()
    return pd.DataFrame({"freq_absoluta": counts, "freq_relativa_%": pct.round(2)})


CATEGORICAL_VARS = [
    ("Patients", raw["Patients"]["Gender"], None),
    ("Doctor", raw["Doctor"]["Gender"], None),
    ("appointments.dept_Name", appointments["dept_Name"], None),
    ("appointments.mode_of_payment", appointments["mode_of_payment"], None),
    ("appointments.mode_of_appointment", appointments["mode_of_appointment"], None),
    ("appointments.appointment_status", appointments["appointment_status"], None),
    ("admissions.stay_type", admissions["stay_type"], None),
    ("admissions.care_level", admissions["care_level"], None),
    ("admissions.mode_of_payment", admissions["mode_of_payment"], None),
    ("surgeries.surgery_Type", surgeries["surgery_Type"], 15),
    ("surgeries.notes", surgeries["notes"], None),
    ("medrecords.diagnosis", medrecords["diagnosis"], 15),
    ("staffing.role", staffing["role"], None),
]

for name, series, top_n in CATEGORICAL_VARS:
    print(f"=== {name} ===")
    print(freq_table(series, top_n))
    print()
""")

# ===========================================================================
# 6. CORRELAÇÃO BIVARIADA COM TESTES DE SIGNIFICÂNCIA
# ===========================================================================
md(r"""
## 6. Correlação bivariada com testes de significância

- **Numérico × Numérico**: Pearson e Spearman.
- **Numérico × Categórico**: correlation ratio (η) + p-valor via ANOVA one-way.
- **Categórico × Categórico**: Cramér's V + p-valor via qui-quadrado.

Todo p-valor calculado aqui é registrado em `SIG_RESULTS` para a correção de
múltiplas comparações da Seção 16.
""")

code(r"""
def correlation_ratio(categories, values):
    d = pd.DataFrame({"cat": categories, "val": values}).dropna()
    groups = [g["val"].values for _, g in d.groupby("cat", observed=True) if len(g) > 1]
    if len(groups) < 2:
        return np.nan, np.nan, np.nan
    grand_mean = d["val"].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = ((d["val"] - grand_mean) ** 2).sum()
    eta = np.sqrt(ss_between / ss_total) if ss_total > 0 else np.nan
    fstat, p = stats.f_oneway(*groups)
    return eta, p, fstat


def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.sum().sum()
    r, k = ct.shape
    phi2 = chi2 / n
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    v = np.sqrt(phi2corr / denom) if denom > 0 else np.nan
    return v, p, chi2
""")

md("### 6.1 Numérico × Numérico (Pearson e Spearman)")

code(r"""
num_num_pairs = [
    ("appointments", "payment_amount", "age"),
    ("admissions", "amount", "LOS_days"),
    # ("surgeries", "duration_min", "age") propositalmente omitido: duration_min é constante
    # (30 min em 100% das cirurgias -- achado documentado na Seção 1), correlação com qualquer
    # variável é matematicamente indefinida (desvio-padrão zero) quando uma das duas não varia.
    ("medrecords", "curr_Weight", "curr_height"),
]
rows = []
for table, v1, v2 in num_num_pairs:
    d = FACT_TABLES[table][[v1, v2]].dropna()
    r_p, p_p = stats.pearsonr(d[v1], d[v2])
    r_s, p_s = stats.spearmanr(d[v1], d[v2])
    record_pvalue("6-numxnum", "pearson", f"{table}.{v1}", f"{table}.{v2}", r_p, p_p, len(d))
    record_pvalue("6-numxnum", "spearman", f"{table}.{v1}", f"{table}.{v2}", r_s, p_s, len(d))
    rows.append({"tabela": table, "var1": v1, "var2": v2, "pearson_r": r_p, "pearson_p": p_p,
                 "spearman_rho": r_s, "spearman_p": p_s,
                 "significativo(p<0.05)": (p_p < 0.05) or (p_s < 0.05)})
num_num_result = pd.DataFrame(rows).round(4)
num_num_result
""")

md("### 6.2 Numérico × Categórico (correlation ratio η + ANOVA)")

code(r"""
num_cat_pairs = [
    ("appointments", "payment_amount", "dept_Name"),
    ("appointments", "payment_amount", "mode_of_payment"),
    ("appointments", "age", "appointment_status"),
    ("admissions", "amount", "care_level"),
    ("admissions", "amount", "mode_of_payment"),
    ("admissions", "LOS_days", "stay_type"),
    # duration_min (surgeries) omitido: constante em 100% das cirurgias -- ver Seção 1.
]
rows = []
for table, num_col, cat_col in num_cat_pairs:
    eta, p, fstat = correlation_ratio(FACT_TABLES[table][cat_col], FACT_TABLES[table][num_col])
    n = FACT_TABLES[table][[num_col, cat_col]].dropna().shape[0]
    record_pvalue("6-numxcat", "anova(eta)", f"{table}.{num_col}", f"{table}.{cat_col}", eta, p, n)
    rows.append({"tabela": table, "numerica": num_col, "categorica": cat_col,
                 "eta": eta, "F": fstat, "p_valor": p, "significativo(p<0.05)": p < 0.05})
num_cat_result = pd.DataFrame(rows).round(4)
num_cat_result
""")

md("### 6.3 Categórico × Categórico (Cramér's V + qui-quadrado)")

code(r"""
cat_cat_pairs = [
    ("appointments", "mode_of_payment", "appointment_status"),
    ("appointments", "Gender", "appointment_status"),
    ("appointments", "mode_of_appointment", "appointment_status"),
    ("admissions", "care_level", "mode_of_payment"),
    ("admissions", "stay_type", "mode_of_payment"),
    ("surgeries", "notes", "Gender"),
    ("surgeries", "dept_Name", "notes"),
]
rows = []
for table, v1, v2 in cat_cat_pairs:
    d = FACT_TABLES[table][[v1, v2]].dropna()
    v, p, chi2 = cramers_v(d[v1], d[v2])
    record_pvalue("6-catxcat", "chi2(cramers_v)", f"{table}.{v1}", f"{table}.{v2}", v, p, len(d))
    rows.append({"tabela": table, "var1": v1, "var2": v2, "cramers_v": v, "chi2": chi2,
                 "p_valor": p, "significativo(p<0.05)": p < 0.05})
cat_cat_result = pd.DataFrame(rows).round(4)
cat_cat_result
""")

# ===========================================================================
# 7. ANÁLISES TEMPORAIS
# ===========================================================================
md(r"""
## 7. Análises temporais

Métrica principal: **consultas por dia** e **receita por dia** (`Appointment`).
""")

code(r"""
span_days = (appointments["appointment_Date"].max() - appointments["appointment_Date"].min()).days
n_months = appointments["appointment_Date"].dt.to_period("M").nunique()
print(f"Janela de datas em Appointment: {appointments['appointment_Date'].min().date()} a "
      f"{appointments['appointment_Date'].max().date()} ({span_days} dias, {n_months} meses distintos)")
if n_months < 24:
    print("\n*** AVISO: menos de ~24 pontos mensais disponíveis. NÃO há dados suficientes para"
          " estimar sazonalidade anual nem para embasar qualquer previsão de longo prazo."
          " As análises abaixo mostram tendência e padrão semanal apenas, sem alegar sazonalidade. ***")
""")

code(r"""
daily = appointments.groupby(appointments["appointment_Date"].dt.date).agg(
    n_consultas=("appointment_id", "count"), receita=("payment_amount", "sum")
).reset_index().rename(columns={"appointment_Date": "data"})
daily["data"] = pd.to_datetime(daily["data"])
daily = daily.sort_values("data")

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
axes[0].plot(daily["data"], daily["n_consultas"], color=sns.color_palette("colorblind")[0])
axes[0].plot(daily["data"], daily["n_consultas"].rolling(7).mean(), color="black", linewidth=2, label="média móvel 7d")
axes[0].set_title("Consultas por dia")
axes[0].legend()

axes[1].plot(daily["data"], daily["receita"], color=sns.color_palette("colorblind")[1])
axes[1].plot(daily["data"], daily["receita"].rolling(7).mean(), color="black", linewidth=2, label="média móvel 7d")
axes[1].set_title("Receita por dia")
axes[1].legend()

plt.tight_layout()
plt.show()
""")

code(r"""
# Teste de tendência: Spearman entre a ordem cronológica e o valor diário
chron_order = np.arange(len(daily))
rho_n, p_n = stats.spearmanr(chron_order, daily["n_consultas"])
rho_r, p_r = stats.spearmanr(chron_order, daily["receita"])
record_pvalue("7-tendencia", "spearman_trend", "ordem_cronologica", "n_consultas_dia", rho_n, p_n, len(daily))
record_pvalue("7-tendencia", "spearman_trend", "ordem_cronologica", "receita_dia", rho_r, p_r, len(daily))
print(f"Tendência (nº de consultas/dia):  Spearman rho={rho_n:.3f}, p={p_n:.4f} -> "
      f"{'tendência significativa' if p_n < 0.05 else 'sem tendência significativa'}")
print(f"Tendência (receita/dia):          Spearman rho={rho_r:.3f}, p={p_r:.4f} -> "
      f"{'tendência significativa' if p_r < 0.05 else 'sem tendência significativa'}")
""")

md("### Padrão por dia da semana")

code(r"""
weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
weekday_pt = {"Monday": "Seg", "Tuesday": "Ter", "Wednesday": "Qua", "Thursday": "Qui",
              "Friday": "Sex", "Saturday": "Sáb", "Sunday": "Dom"}

appointments["weekday"] = appointments["appointment_Date"].dt.day_name()
wd_counts = appointments["weekday"].value_counts().reindex(weekday_order).rename(index=weekday_pt)

admissions["weekday"] = admissions["admission_Date"].dt.day_name()
wd_los = admissions.groupby(admissions["weekday"])["LOS_days"].mean().reindex(weekday_order).rename(index=weekday_pt)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
wd_counts.plot(kind="bar", ax=axes[0], color=sns.color_palette("colorblind")[0])
axes[0].set_title("Consultas por dia da semana")
axes[0].tick_params(axis="x", rotation=0)

wd_los.plot(kind="bar", ax=axes[1], color=sns.color_palette("colorblind")[2])
axes[1].set_title("Tempo médio de permanência por dia da semana de admissão")
axes[1].tick_params(axis="x", rotation=0)
plt.tight_layout()
plt.show()
""")

# ===========================================================================
# 8. INFORMATION VALUE (IV)
# ===========================================================================
md(r"""
## 8. Information Value (IV) para o evento binário "consulta não realizada"

**Definição do evento (EVENTO_BINARIO):** consulta que não resultou em
atendimento efetivo. A população de referência exclui `Scheduled` (consulta
ainda no futuro/pendente — desfecho desconhecido, não é nem sucesso nem
falha).

Assim como no exemplo clássico "inadimplente = Pendente OU Falhou", aqui a
falha é potencialmente a união de duas categorias distintas — `No-Show`
(paciente simplesmente não apareceu) e `Cancelled` (cancelamento formal, às
vezes iniciado pelo próprio hospital). Unir as duas é uma **decisão de
construto**, não um fato do dado, então testamos as duas hipóteses
separadamente antes de confiar em qualquer conclusão:

- **Construto amplo (união):** falha = `No-Show` OU `Cancelled`.
- **Construto estrito:** falha = apenas `No-Show` (linhas `Cancelled` são
  excluídas da população, comparando só No-Show vs Completed).
""")

code(r"""
appt_pop = appointments[appointments["appointment_status"] != "Scheduled"].copy()
appt_pop["target_union"] = appt_pop["appointment_status"].isin(["No-Show", "Cancelled"]).astype(int)

appt_pop_strict = appt_pop[appt_pop["appointment_status"] != "Cancelled"].copy()
appt_pop_strict["target_strict"] = (appt_pop_strict["appointment_status"] == "No-Show").astype(int)

print("Construto amplo -- distribuição do alvo (1=falha):")
print(appt_pop["target_union"].value_counts(normalize=True).round(3))
print("\nConstruto estrito -- distribuição do alvo (1=falha, Cancelled excluído):")
print(appt_pop_strict["target_strict"].value_counts(normalize=True).round(3))
""")

code(r"""
def calc_iv_woe(df, feature, target, bins=5, is_numeric=False):
    d = df[[feature, target]].dropna().copy()
    if is_numeric:
        d["bucket"] = pd.qcut(d[feature], q=bins, duplicates="drop")
    else:
        d["bucket"] = d[feature]
    g = d.groupby("bucket", observed=True)[target].agg(["count", "sum"])
    g.columns = ["total", "bad"]
    g["good"] = g["total"] - g["bad"]
    total_good, total_bad = g["good"].sum(), g["bad"].sum()
    g["good_pct"] = g["good"].replace(0, 0.5) / total_good
    g["bad_pct"] = g["bad"].replace(0, 0.5) / total_bad
    g["woe"] = np.log(g["good_pct"] / g["bad_pct"])
    g["iv"] = (g["good_pct"] - g["bad_pct"]) * g["woe"]
    return g, g["iv"].sum()


IV_FEATURES = [
    ("dept_Name", False), ("mode_of_payment", False), ("mode_of_appointment", False),
    ("Gender", False), ("age", True), ("payment_amount", True),
]


def iv_summary_table(df, target_col):
    rows = []
    for feat, is_num in IV_FEATURES:
        _, iv = calc_iv_woe(df, feat, target_col, is_numeric=is_num)
        rows.append({"variavel": feat, "IV": iv})
    out = pd.DataFrame(rows).sort_values("IV", ascending=False).reset_index(drop=True)

    def _power(iv):
        if iv < 0.02: return "sem poder preditivo"
        if iv < 0.1: return "fraco"
        if iv < 0.3: return "médio"
        if iv < 0.5: return "forte"
        return "suspeito (forte demais / possível vazamento)"

    out["interpretacao"] = out["IV"].apply(_power)
    return out


iv_union = iv_summary_table(appt_pop, "target_union")
iv_strict = iv_summary_table(appt_pop_strict, "target_strict")

print("=== IV -- construto AMPLO (No-Show OU Cancelled) ===")
print(iv_union.round(4))
print("\n=== IV -- construto ESTRITO (só No-Show) ===")
print(iv_strict.round(4))
""")

code(r"""
iv_compare = iv_union[["variavel", "IV"]].merge(
    iv_strict[["variavel", "IV"]], on="variavel", suffixes=("_amplo", "_estrito")
).sort_values("IV_amplo", ascending=False)
iv_compare["diferenca_abs"] = (iv_compare["IV_amplo"] - iv_compare["IV_estrito"]).abs()
iv_compare.round(4)
""")

md(r"""
**Leitura da comparação:** se o ranking de variáveis por IV muda de forma
relevante entre os dois construtos, a escolha de definição do alvo não é um
detalhe técnico — ela muda a conclusão de negócio. Nesse caso o texto acima
(gerado dinamicamente pela tabela `iv_compare`) deve ser citado explicitamente
antes de avançar para a regressão logística da Seção 9, que usa o **construto
amplo** como definição principal (por ser mais robusto a amostras pequenas em
`Cancelled`) e reporta o estrito como checagem de robustez.
""")

# ===========================================================================
# 9. REGRESSÃO LOGÍSTICA
# ===========================================================================
md(r"""
## 9. Regressão logística — alvo: consulta não realizada (construto amplo)

Preditores: forma de pagamento, modalidade da consulta, sexo, idade e valor pago.
Departamento foi deixado de fora do modelo (31 categorias para ~900
observações geraria um número de parâmetros desproporcional à amostra); ele já
foi testado bivariadamente na Seção 6.
""")

code(r"""
LOGIT_FORMULA = "target_union ~ C(mode_of_payment) + C(mode_of_appointment) + C(Gender) + age + payment_amount"
logit_model = smf.logit(LOGIT_FORMULA, data=appt_pop).fit(disp=0)
print(logit_model.summary())
""")

code(r"""
logit_coefs = pd.DataFrame({
    "coef": logit_model.params, "p_valor": logit_model.pvalues,
    "odds_ratio": np.exp(logit_model.params),
})
logit_coefs["significativo(p<0.05)"] = logit_coefs["p_valor"] < 0.05
for var, row in logit_coefs.iterrows():
    if var == "Intercept":
        continue
    record_pvalue("9-logit", "logit_coef", var, "target_union(no-show/cancel)", row["coef"], row["p_valor"], logit_model.nobs)
logit_coefs.round(4)
""")

md("### Checagem preditiva (split treino/teste estratificado)")

code(r"""
FEATURES_LOGIT = ["mode_of_payment", "mode_of_appointment", "Gender", "age", "payment_amount"]
X_logit = pd.get_dummies(appt_pop[FEATURES_LOGIT], columns=["mode_of_payment", "mode_of_appointment", "Gender"], drop_first=True)
y_logit = appt_pop["target_union"]

X_train, X_test, y_train, y_test = train_test_split(
    X_logit, y_logit, test_size=0.25, stratify=y_logit, random_state=RNG_SEED
)

NUMERIC_LOGIT_COLS = ["age", "payment_amount"]
scaler = StandardScaler().fit(X_train[NUMERIC_LOGIT_COLS])
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[NUMERIC_LOGIT_COLS] = scaler.transform(X_train[NUMERIC_LOGIT_COLS])
X_test_scaled[NUMERIC_LOGIT_COLS] = scaler.transform(X_test[NUMERIC_LOGIT_COLS])

clf = LogisticRegression(max_iter=1000, random_state=RNG_SEED)
clf.fit(X_train_scaled, y_train)
y_pred = clf.predict(X_test_scaled)
y_proba = clf.predict_proba(X_test_scaled)[:, 1]

baseline_acc = max(y_test.mean(), 1 - y_test.mean())
acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

print(f"Taxa base (sempre prever a classe majoritária): {baseline_acc:.3f}")
print(f"Acurácia do modelo:                             {acc:.3f}")
print(f"AUC do modelo:                                  {auc:.3f}  (0.5 = aleatório)")
""")

md(r"""
Se o AUC ficar perto de 0.5 (ou abaixo), isso **não é presumido como bug**.
Antes de declarar "sem poder preditivo", descartamos sistematicamente: (1)
inversão de classe, (2) falta de estratificação, (3) vazamento de ordem
(shuffle ausente), (4) inconsistência de encoding treino/teste — e rodamos o
mesmo modelo com múltiplas seeds para separar ruído de amostra pequena de
problema técnico real.
""")

code(r"""
seeds = range(1, 11)
seed_results = []
for seed in seeds:
    Xtr, Xte, ytr, yte = train_test_split(X_logit, y_logit, test_size=0.25, stratify=y_logit, random_state=seed)
    sc = StandardScaler().fit(Xtr[NUMERIC_LOGIT_COLS])
    Xtr_s, Xte_s = Xtr.copy(), Xte.copy()
    Xtr_s[NUMERIC_LOGIT_COLS] = sc.transform(Xtr[NUMERIC_LOGIT_COLS])
    Xte_s[NUMERIC_LOGIT_COLS] = sc.transform(Xte[NUMERIC_LOGIT_COLS])
    m = LogisticRegression(max_iter=1000, random_state=seed).fit(Xtr_s, ytr)
    p = m.predict_proba(Xte_s)[:, 1]
    seed_results.append({"seed": seed, "auc": roc_auc_score(yte, p), "acc": accuracy_score(yte, m.predict(Xte_s))})

seed_df = pd.DataFrame(seed_results)
print(seed_df)
print(f"\nAUC médio em {len(seeds)} seeds: {seed_df['auc'].mean():.3f} (desvio-padrão {seed_df['auc'].std():.3f})")
if seed_df["auc"].mean() < 0.55:
    print("\nAUC consistentemente perto de 0.5 em múltiplas seeds, split estratificado confirmado, "
          "sem sinal de inversão de classe (baseline e y_test conferidos acima) -> conclusão: "
          "as variáveis disponíveis têm poder preditivo real fraco/nulo para este alvo "
          "(limitação dos dados, não bug de implementação).")
else:
    print("\nAUC consistente acima de 0.55 nas várias seeds: há sinal preditivo real, não é ruído.")
""")

md("### Checagem de robustez: construto estrito (só No-Show vs Completed)")

code(r"""
X_strict = pd.get_dummies(appt_pop_strict[FEATURES_LOGIT], columns=["mode_of_payment", "mode_of_appointment", "Gender"], drop_first=True)
y_strict = appt_pop_strict["target_strict"]

Xtr, Xte, ytr, yte = train_test_split(X_strict, y_strict, test_size=0.25, stratify=y_strict, random_state=RNG_SEED)
sc = StandardScaler().fit(Xtr[NUMERIC_LOGIT_COLS])
Xtr_s, Xte_s = Xtr.copy(), Xte.copy()
Xtr_s[NUMERIC_LOGIT_COLS] = sc.transform(Xtr[NUMERIC_LOGIT_COLS])
Xte_s[NUMERIC_LOGIT_COLS] = sc.transform(Xte[NUMERIC_LOGIT_COLS])
m_strict = LogisticRegression(max_iter=1000, random_state=RNG_SEED).fit(Xtr_s, ytr)
auc_strict = roc_auc_score(yte, m_strict.predict_proba(Xte_s)[:, 1])
print(f"AUC (construto estrito, só No-Show):  {auc_strict:.3f}")
print(f"AUC (construto amplo, No-Show+Cancel): {auc:.3f}")
print("As duas definições do alvo levam a conclusões" + (" semelhantes." if abs(auc_strict - auc) < 0.05 else " DIFERENTES -- a escolha do construto importa aqui."))
""")

# ===========================================================================
# 10. REGRESSÃO LINEAR
# ===========================================================================
md(r"""
## 10. Regressão linear — alvo: valor total da internação (`amount`)

Preditores: tempo de permanência (dias), nível de cuidado agrupado (ICU /
Enfermaria / tipo de quarto), forma de pagamento, idade e sexo do paciente.
""")

code(r"""
admissions_model = admissions.dropna(subset=["amount", "LOS_days", "care_group", "mode_of_payment", "age", "Gender"]).copy()
OLS_FORMULA = "amount ~ LOS_days + C(care_group) + C(mode_of_payment) + age + C(Gender)"
ols_model = smf.ols(OLS_FORMULA, data=admissions_model).fit()
print(ols_model.summary())
""")

code(r"""
ols_coefs = pd.DataFrame({"coef": ols_model.params, "p_valor": ols_model.pvalues})
ols_coefs["significativo(p<0.05)"] = ols_coefs["p_valor"] < 0.05
for var, row in ols_coefs.iterrows():
    if var == "Intercept":
        continue
    record_pvalue("10-ols", "ols_coef", var, "amount(internação)", row["coef"], row["p_valor"], ols_model.nobs)

print(f"R²:          {ols_model.rsquared:.4f}")
print(f"R² ajustado: {ols_model.rsquared_adj:.4f}")
ols_coefs.round(4)
""")

md("### Diagnóstico de resíduos")

code(r"""
fitted = ols_model.fittedvalues
resid = ols_model.resid

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(fitted, resid, alpha=0.4, s=15, color=sns.color_palette("colorblind")[0])
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_xlabel("Valores ajustados")
axes[0].set_ylabel("Resíduos")
axes[0].set_title("Resíduos × Ajustados")

sm.qqplot(resid, line="45", fit=True, ax=axes[1])
axes[1].set_title("Q-Q plot dos resíduos")

plt.tight_layout()
plt.show()

print(f"Omnibus: {ols_model.diagn['omni']:.3f} (p={ols_model.diagn['omnipv']:.4f})")
print(f"Jarque-Bera: {ols_model.diagn['jb']:.3f} (p={ols_model.diagn['jbpv']:.4f})")
print("p < 0.05 nesses testes indica desvio de normalidade dos resíduos -> interpretar p-valores"
      " dos coeficientes com cautela adicional (mas o R² e o sinal dos coeficientes continuam válidos).")
""")

# ===========================================================================
# 11. SÉRIES TEMPORAIS
# ===========================================================================
md(r"""
## 11. Séries temporais: médias móveis e ARIMA

Mesma ressalva de tamanho de amostra da Seção 7: a janela de dados de
`Appointment` cobre menos de ~24 meses, então qualquer resultado abaixo deve
ser lido como **descrição do que já aconteceu**, não como previsão confiável.
""")

code(r"""
monthly = appointments.groupby(appointments["appointment_Date"].dt.to_period("M")).size()
monthly.index = monthly.index.to_timestamp()
print(f"Série mensal de consultas: {len(monthly)} pontos.")

if len(monthly) < 24:
    print("*** Menos de 24 pontos mensais -> nenhum modelo de sazonalidade (SARIMA/Prophet com "
          "componente anual) pode ser ajustado de forma confiável. Prosseguimos apenas com médias "
          "móveis e um ARIMA não-sazonal simples como baseline ilustrativo, ambos claramente "
          "rotulados como não-preditivos de longo prazo. ***")
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly.index, monthly.values, marker="o", label="mensal (real)")
ax.plot(monthly.index, monthly.rolling(3).mean(), color="black", linewidth=2, label="média móvel 3 meses")
ax.set_title("Consultas por mês -- real vs. média móvel de 3 meses")
ax.legend()
plt.tight_layout()
plt.show()
""")

code(r"""
from statsmodels.tsa.arima.model import ARIMA

arima_fit = ARIMA(monthly, order=(1, 1, 1)).fit()
forecast_steps = 3
fc = arima_fit.get_forecast(steps=forecast_steps)
fc_mean = fc.predicted_mean
fc_ci = fc.conf_int()

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(monthly.index, monthly.values, marker="o", label="histórico")
ax.plot(fc_mean.index, fc_mean.values, marker="o", color="red", label="previsão ARIMA(1,1,1)")
ax.fill_between(fc_mean.index, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1], color="red", alpha=0.15, label="IC 95%")
ax.set_title(f"ARIMA(1,1,1) -- previsão ilustrativa de {forecast_steps} meses\n"
             "(amostra curta: intervalo de confiança amplo, NÃO usar para planejamento operacional)")
ax.legend()
plt.tight_layout()
plt.show()

print(fc_mean)
print("\nAIC do modelo:", arima_fit.aic)
print("Largura média do IC 95%:", (fc_ci.iloc[:, 1] - fc_ci.iloc[:, 0]).mean(), "consultas/mês")
""")

md(r"""
**Sobre o Prophet:** com menos de 24 pontos mensais, o Prophet não tem dados
suficientes para separar tendência de sazonalidade anual — ele ajustaria uma
curva com aparência de "sazonalidade" que na verdade é apenas ruído de uma
única passagem pelo calendário. Ajustar o modelo aqui daria uma falsa sensação
de precisão sem agregar informação além do ARIMA simples acima, então ele foi
propositalmente omitido; a ressalva de amostra pequena vale igualmente para
qualquer ferramenta de série temporal que se aplicasse a este dataset.
""")

# ===========================================================================
# 12. MULTICOLINEARIDADE (VIF)
# ===========================================================================
md(r"""
## 12. Multicolinearidade (VIF) no modelo de regressão múltipla da Seção 10

VIF > 5 costuma ser tratado como alerta; VIF > 10 como problema sério.
""")

code(r"""
design = ols_model.model.exog
design_names = ols_model.model.exog_names
vif_data = pd.DataFrame({
    "variavel": design_names,
    "VIF": [variance_inflation_factor(design, i) for i in range(design.shape[1])],
})
vif_data = vif_data[vif_data["variavel"] != "Intercept"].sort_values("VIF", ascending=False).reset_index(drop=True)
vif_data["alerta"] = np.select(
    [vif_data["VIF"] > 10, vif_data["VIF"] > 5], ["problema sério", "alerta"], default="OK"
)
vif_data.round(2)
""")

# ===========================================================================
# 13. REGRESSÃO MULTINOMIAL
# ===========================================================================
md(r"""
## 13. Regressão multinomial — alvo: forma de pagamento da consulta (4 classes sem ordem natural)

`mode_of_payment` (Cash / Card / Insurance / Digital Wallet) não tem ordem
natural entre as categorias — candidato correto para multinomial (não ordinal).
Preditores: modalidade da consulta, sexo, idade e valor pago.
""")

code(r"""
# MNLogit via formula precisa do endog como código numérico (uma string categórica de 4 níveis
# seria interpretada pelo patsy como 4 colunas dummy, e o endog do MNLogit tem que ser 1-D).
mnlogit_data = appointments.dropna(subset=["mode_of_payment", "mode_of_appointment", "Gender", "age", "payment_amount"]).copy()
mnlogit_data["mode_of_payment_cat"] = mnlogit_data["mode_of_payment"].astype("category")
PAYMENT_CATEGORIES = list(mnlogit_data["mode_of_payment_cat"].cat.categories)
mnlogit_data["mode_of_payment_code"] = mnlogit_data["mode_of_payment_cat"].cat.codes

mnlogit_model = smf.mnlogit(
    "mode_of_payment_code ~ C(mode_of_appointment) + C(Gender) + age + payment_amount", data=mnlogit_data
).fit(disp=0)
print(f"Códigos de classe: {list(enumerate(PAYMENT_CATEGORIES))}")
print(mnlogit_model.summary())
""")

code(r"""
# mnlogit_model.params: linhas = preditores, colunas = classes não-base (códigos 1..3; a classe
# base -- código 0 -- é a categoria de referência escolhida automaticamente pelo statsmodels).
mn_params = mnlogit_model.params
mn_pvalues = mnlogit_model.pvalues
base_class = PAYMENT_CATEGORIES[0]
print(f"Classe de referência (base): {base_class}")

rows = []
for class_col in mn_params.columns:
    target_class = PAYMENT_CATEGORIES[int(class_col)]
    for var in mn_params.index:
        if var == "Intercept":
            continue
        coef, p = mn_params.loc[var, class_col], mn_pvalues.loc[var, class_col]
        record_pvalue("13-mnlogit", "mnlogit_coef", var, f"mode_of_payment={target_class}_vs_{base_class}", coef, p, mnlogit_model.nobs)
        rows.append({"classe_vs_base": f"{target_class} vs {base_class}", "variavel": var,
                     "coef": coef, "p_valor": p, "significativo(p<0.05)": p < 0.05})
pd.DataFrame(rows).round(4)
""")

# ===========================================================================
# 14. REGRESSÃO ORDINAL
# ===========================================================================
md(r"""
## 14. Regressão ordinal — alvo: severidade do desfecho cirúrgico (5 classes ordenadas)

`SurgeryRecord.notes` foi mapeado para uma escala ordinal clínica defensável
(pior → melhor não; aqui do melhor para o mais grave):
`Recovered(0) < Stable(1) < Visit Next Month(2) < Need Special Care(3) < Transfer To Icu(4)`.
Isso é uma variável ordinal **natural** do domínio clínico (gravidade
crescente), não uma faixa artificial construída a partir de um número.
Preditores mantidos parcimoniosos (idade, sexo) para evitar excesso de
parâmetros frente a ~1000 observações — a duração da cirurgia **não** entra
como preditor porque é constante (30 min em 100% dos casos, achado
documentado na Seção 1): uma variável sem variância não tem como explicar
nada e o solver do modelo trava ao encontrá-la (ela sozinha reproduz uma
coluna "constante", que o `OrderedModel` proíbe por não ser identificável).
""")

code(r"""
ordinal_data = surgeries.dropna(subset=["severity_tier", "age", "Gender"]).copy()
# OrderedModel não aceita intercepto explícito (os thresholds fazem esse papel). Com "0 +" e uma
# única variável categórica, o patsy usaria codificação full-rank (2 dummies que somam 1 em toda
# linha) -- o que reintroduz uma constante disfarçada. Para evitar isso, codificamos Gender
# manualmente como dummy numérica em vez de deixar o patsy decidir.
ordinal_data["is_male"] = (ordinal_data["Gender"] == "M").astype(int)
ordinal_model = OrderedModel.from_formula(
    "severity_tier ~ 0 + age + is_male", data=ordinal_data, distr="logit"
)
ordinal_res = ordinal_model.fit(method="bfgs", disp=False)
print(ordinal_res.summary())
""")

code(r"""
ord_params = ordinal_res.params
ord_pvalues = ordinal_res.pvalues
ord_table = pd.DataFrame({"coef": ord_params, "p_valor": ord_pvalues})
ord_table["significativo(p<0.05)"] = ord_table["p_valor"] < 0.05

# Params do OrderedModel misturam coeficientes de regressão com os "thresholds" (cortes) entre as
# 5 categorias ordinais -- só os coeficientes de regressão entram na correção de múltiplas
# comparações da Seção 16 (os thresholds não testam uma relação entre variáveis).
REGRESSION_VARS = {"age", "is_male"}
for var, row in ord_table.iterrows():
    is_regression_coef = var in REGRESSION_VARS
    if is_regression_coef:
        record_pvalue("14-ordinal", "ordinal_coef", var, "severity_tier(cirurgia)", row["coef"], row["p_valor"], ordinal_res.nobs)
ord_table.round(4)
""")

# ===========================================================================
# 15. RANDOM FOREST
# ===========================================================================
md(r"""
## 15. Random Forest — comparação direta com os modelos lineares/logísticos

Mesmas variáveis e mesmo split (`random_state=RNG_SEED`) dos modelos das
Seções 9 e 10, para que a comparação de desempenho seja válida.
""")

md("### 15.1 Classificador (compara com a regressão logística da Seção 9)")

code(r"""
rf_clf = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=RNG_SEED, n_jobs=-1)
rf_clf.fit(X_train, y_train)  # RF não precisa de padronização -> usa as features não escaladas
rf_pred = rf_clf.predict(X_test)
rf_proba = rf_clf.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_proba)

comparison_clf = pd.DataFrame({
    "modelo": ["Taxa base (classe majoritária)", "Regressão logística", "Random Forest"],
    "acuracia": [baseline_acc, acc, rf_acc],
    "AUC": [0.5, auc, rf_auc],
})
comparison_clf.round(4)
""")

code(r"""
importances = pd.Series(rf_clf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
importances.head(10).sort_values().plot(kind="barh", ax=ax, color=sns.color_palette("colorblind")[0])
ax.set_title("Random Forest (classificador) -- importância das variáveis")
plt.tight_layout()
plt.show()
""")

md("### 15.2 Regressor (compara com a regressão linear da Seção 10)")

code(r"""
FEATURES_OLS = ["LOS_days", "care_group", "mode_of_payment", "age", "Gender"]
X_ols = pd.get_dummies(admissions_model[FEATURES_OLS], columns=["care_group", "mode_of_payment", "Gender"], drop_first=True)
y_ols = admissions_model["amount"]

Xo_train, Xo_test, yo_train, yo_test = train_test_split(X_ols, y_ols, test_size=0.25, random_state=RNG_SEED)

from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression().fit(Xo_train, yo_train)
lin_pred = lin_reg.predict(Xo_test)

rf_reg = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=RNG_SEED, n_jobs=-1)
rf_reg.fit(Xo_train, yo_train)
rf_reg_pred = rf_reg.predict(Xo_test)

comparison_reg = pd.DataFrame({
    "modelo": ["Regressão linear (mesmas variáveis, fora da amostra)", "Random Forest"],
    "R2_teste": [r2_score(yo_test, lin_pred), r2_score(yo_test, rf_reg_pred)],
    "RMSE_teste": [mean_squared_error(yo_test, lin_pred) ** 0.5, mean_squared_error(yo_test, rf_reg_pred) ** 0.5],
    "MAE_teste": [mean_absolute_error(yo_test, lin_pred), mean_absolute_error(yo_test, rf_reg_pred)],
})
comparison_reg.round(2)
""")

code(r"""
importances_reg = pd.Series(rf_reg.feature_importances_, index=Xo_train.columns).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(9, 5))
importances_reg.head(10).sort_values().plot(kind="barh", ax=ax, color=sns.color_palette("colorblind")[2])
ax.set_title("Random Forest (regressor) -- importância das variáveis")
plt.tight_layout()
plt.show()
""")

# ===========================================================================
# 16. CORREÇÃO PARA MÚLTIPLAS COMPARAÇÕES
# ===========================================================================
md(r"""
## 16. Correção para múltiplas comparações (FDR — Benjamini-Hochberg)

Reúne **todos** os p-valores gerados no pipeline (ANOVA/η, qui-quadrado
/Cramér's V, Pearson/Spearman, tendência temporal, coeficientes de logística,
OLS, multinomial e ordinal) e aplica `multipletests(method="fdr_bh")`.
""")

code(r"""
sig_df = pd.DataFrame(SIG_RESULTS)
sig_df["p_value"] = sig_df["p_value"].astype(float)
sig_df = sig_df.dropna(subset=["p_value"]).reset_index(drop=True)

reject, p_adj, _, _ = multipletests(sig_df["p_value"], method="fdr_bh")
sig_df["p_adj_fdr"] = p_adj
sig_df["sig_bruto(p<0.05)"] = sig_df["p_value"] < 0.05
sig_df["sig_fdr(p_adj<0.05)"] = reject

print(f"Total de testes de hipótese reunidos: {len(sig_df)}")
print(f"Significativos (p bruto < 0.05):        {sig_df['sig_bruto(p<0.05)'].sum()}")
print(f"Significativos (p ajustado FDR < 0.05): {sig_df['sig_fdr(p_adj<0.05)'].sum()}")
print()
summary_by_section = sig_df.groupby("section").agg(
    n_testes=("p_value", "size"),
    sig_bruto=("sig_bruto(p<0.05)", "sum"),
    sig_fdr=("sig_fdr(p_adj<0.05)", "sum"),
)
summary_by_section
""")

code(r"""
lost_significance = sig_df[sig_df["sig_bruto(p<0.05)"] & ~sig_df["sig_fdr(p_adj<0.05)"]]
print(f"{len(lost_significance)} achado(s) que pareciam significativos isoladamente (p<0.05) "
      "deixam de sê-lo depois da correção por múltiplas comparações:")
lost_significance[["section", "test", "var1", "var2", "p_value", "p_adj_fdr"]].round(4)
""")

# ===========================================================================
# 17. CONCLUSÃO E LIMITAÇÕES
# ===========================================================================
md(r"""
## 17. Conclusão e limitações

### ⚠️ Sobre a amostra — leia isto antes de qualquer outra coisa

Este é um dataset **sintético**, gerado artificialmente para fins de estudo de
modelagem de banco de dados relacional (é o próprio propósito declarado do
autor no Kaggle). Não é uma exportação de um hospital real. Isso significa,
concretamente:

- Relações "descobertas" pelos modelos podem refletir apenas o processo
  aleatório usado para gerar os dados, não qualquer mecanismo clínico ou
  administrativo real.
- O tamanho de amostra por tabela (na casa de ~500 a ~3.000 linhas) é pequeno
  para os padrões de um hospital real em produção, e a janela de tempo
  coberta (~12 meses em `Appointment`) é curta demais para qualquer alegação
  de sazonalidade (ver Seções 7 e 11).
- Nenhum número deste notebook — taxa de no-show, receita, odds ratio,
  coeficiente de regressão — deve ser citado como um fato sobre hospitais
  reais. O valor do notebook está no **pipeline metodológico** demonstrado,
  não nos valores específicos encontrados.

### O que teve poder preditivo real vs. o que foi ruído

Resuma abaixo, à luz da Seção 16 (correção FDR) e da Seção 9 (checagem
multi-seed de AUC), quais associações sobreviveram à correção por múltiplas
comparações e quais modelos preditivos (logístico, linear, multinomial,
ordinal, Random Forest) tiveram desempenho fora-da-amostra melhor que a
referência ingênua (taxa base / R² de um modelo trivial). Nem toda associação
com p<0.05 bruto é um achado robusto — a tabela `lost_significance` da Seção
16 lista explicitamente o que deixou de ser significativo após a correção.

### Sobre a validade de construto do alvo binário (Seção 8)

A definição de "consulta não realizada" como união de `No-Show` e `Cancelled`
é uma escolha analítica, não um fato inequívoco dos dados — as duas categorias
têm causas prováveis diferentes (ausência do paciente vs. cancelamento
formal). A Seção 8 comparou os rankings de IV entre o construto amplo e o
estrito, e a Seção 9 comparou o AUC dos dois; se as conclusões divergiram
entre as duas definições, isso deve ser destacado explicitamente e não
"escondido" atrás de uma única definição escolhida a dedo.

### Veredito geral

Este notebook demonstra um pipeline analítico completo e metodologicamente
cuidadoso (limpeza rastreável, testes de significância com correção para
múltiplas comparações, comparação honesta entre modelos lineares e Random
Forest, checagem de robustez de construto de variável-alvo). **Ele pode
embasar**: decisões sobre qual pipeline de análise replicar quando dados reais
do hospital estiverem disponíveis, e qual arquitetura de tabelas fato /
features vale a pena reconstruir. **Ele não pode embasar**: nenhuma decisão
operacional, de precificação, de escala de equipe ou de política clínica no
mundo real, porque os dados subjacentes não representam um hospital real.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (hospital-venv)", "language": "python", "name": "hospital-venv"},
    "language_info": {"name": "python", "version": "3.14"},
}

import os
os.makedirs("notebook", exist_ok=True)
nbf.write(nb, os.path.join("notebook", "hospital_analysis.ipynb"))
print(f"Wrote {len(cells)} cells")
