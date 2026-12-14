"""Datasets and their domain Knowledge Graphs.

* Adult Income (UCI)                - socio-economic, census coding rules
* CDC Diabetes Health Indicators    - healthcare, WHO / CDC clinical knowledge
* IoT Network Traffic (simulated)   - cyber-security, UCO-style network KG
  The lab capture used in the KIPPS paper is not public, therefore we re-create an IoT
  smart-home capture (camera, smart plug, motion sensor, tag manager) with benign and
  attack events following the description in Sec. IV-D of the paper.
"""
from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .kg import IN, NOTIN, RANGE, ColumnSpec, Generaliser, KnowledgeGraph, Rule


@dataclass
class Dataset:
    name: str
    kg: KnowledgeGraph
    train: pd.DataFrame
    test: pd.DataFrame
    target: str
    ml_drop: list
    aia_sensitive: str
    aia_qis: list
    regression: Callable          # (df, ref_df) -> (X DataFrame, y Series)
    featurize: Optional[Callable] = None


def _cat(name, cats):
    return ColumnSpec(name, "cat", categories=[str(c) for c in cats])


def _num(name, lo, hi, bins, integer=True):
    return ColumnSpec(name, "num", lo=lo, hi=hi, bins=bins, integer=integer)


# =============================================================================================
# Adult Income
# =============================================================================================
ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
              "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
              "hours-per-week", "native-country", "income"]

EDU_NUM = {"Preschool": 1, "1st-4th": 2, "5th-6th": 3, "7th-8th": 4, "9th": 5, "10th": 6,
           "11th": 7, "12th": 8, "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11,
           "Assoc-acdm": 12, "Bachelors": 13, "Masters": 14, "Prof-school": 15, "Doctorate": 16}

REGIONS = {
    "United-States": ["United-States"],
    "North-America-Other": ["Canada", "Outlying-US(Guam-USVI-etc)"],
    "Latin-America": ["Mexico", "Puerto-Rico", "Cuba", "Jamaica", "Dominican-Republic",
                      "El-Salvador", "Guatemala", "Columbia", "Haiti", "Nicaragua", "Peru",
                      "Ecuador", "Trinadad&Tobago", "Honduras"],
    "Europe": ["England", "Germany", "Italy", "Poland", "Portugal", "France", "Greece",
               "Ireland", "Yugoslavia", "Scotland", "Hungary", "Holand-Netherlands"],
    "Asia": ["Philippines", "India", "China", "South", "Japan", "Vietnam", "Taiwan", "Iran",
             "Hong", "Thailand", "Cambodia", "Laos"],
    "Unknown": ["?"],
}

ADULT_DOMAINS = {   # public domains documented in adult.names
    "workclass": ["Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov", "Local-gov",
                  "State-gov", "Without-pay", "Never-worked", "?"],
    "education": list(EDU_NUM),
    "marital-status": ["Married-civ-spouse", "Divorced", "Never-married", "Separated",
                       "Widowed", "Married-spouse-absent", "Married-AF-spouse"],
    "occupation": ["Tech-support", "Craft-repair", "Other-service", "Sales", "Exec-managerial",
                   "Prof-specialty", "Handlers-cleaners", "Machine-op-inspct", "Adm-clerical",
                   "Farming-fishing", "Transport-moving", "Priv-house-serv", "Protective-serv",
                   "Armed-Forces", "?"],
    "relationship": ["Wife", "Own-child", "Husband", "Not-in-family", "Other-relative",
                     "Unmarried"],
    "race": ["White", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other", "Black"],
    "sex": ["Female", "Male"],
    "native-country": [c for cs in REGIONS.values() for c in cs],
    "income": ["<=50K", ">50K"],
}
MARRIED = ("Married-civ-spouse", "Married-AF-spouse")


def build_adult_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph("adult", raw_columns=list(ADULT_COLS))
    st = kg.store
    for e, n in EDU_NUM.items():
        st.add(f"edu:{e}", "rdf:type", "EducationLevel")
        st.add(f"edu:{e}", "hasYearsOfEducation", n)
    for e in ("Masters", "Prof-school", "Doctorate"):
        st.add(f"edu:{e}", "rdf:type", "AdvancedDegree")
    for region, countries in REGIONS.items():
        st.add(f"region:{region}", "rdf:type", "Region")
        for c in countries:
            st.add(f"country:{c}", "locatedIn", f"region:{region}")
    st.add("rel:Husband", "impliesSex", "Male")
    st.add("rel:Wife", "impliesSex", "Female")
    for r in ("Husband", "Wife"):
        for m in MARRIED:
            st.add(f"rel:{r}", "impliesMaritalStatus", m)

    for c, dom in ADULT_DOMAINS.items():
        kg.specs[c] = _cat(c, dom)
    kg.specs["age"] = _num("age", 17, 90, [(17, 24), (25, 34), (35, 44), (45, 54), (55, 64), (65, 90)])
    kg.specs["fnlwgt"] = _num("fnlwgt", 12285, 1490400,
                              [(12285, 49999), (50000, 99999), (100000, 149999), (150000, 199999),
                               (200000, 249999), (250000, 299999), (300000, 399999),
                               (400000, 599999), (600000, 1490400)])
    kg.specs["education-num"] = _num("education-num", 1, 16, [(i, i) for i in range(1, 17)])
    kg.specs["capital-gain"] = _num("capital-gain", 0, 99999,
                                    [(0, 0), (1, 4999), (5000, 9999), (10000, 49999), (50000, 99999)])
    kg.specs["capital-loss"] = _num("capital-loss", 0, 4356,
                                    [(0, 0), (1, 1499), (1500, 1999), (2000, 4356)])
    kg.specs["hours-per-week"] = _num("hours-per-week", 1, 99,
                                      [(1, 19), (20, 34), (35, 39), (40, 40), (41, 49), (50, 59), (60, 99)])

    # Generaliser: native-country (rare countries are quasi-identifiers) -> region
    def gen_country(s):
        return np.array([st.obj(f"country:{c}", "locatedIn", "region:Unknown").split(":", 1)[1]
                         for c in s.astype(str)])

    region_members = {r: sorted(c.split(":", 1)[1] for c in st.subjects("locatedIn", f"region:{r}"))
                      for r in REGIONS}

    def sample_country(regions, rng):
        out = np.empty(len(regions), dtype=object)
        for r, members in region_members.items():
            m = regions == r
            if m.any():
                out[m] = rng.choice(members, size=m.sum())
        return out

    kg.generalisers.append(Generaliser("native-country", "native-region", list(REGIONS),
                                       gen_country, sample_country))

    # Rules obtained by querying the KG
    for e in EDU_NUM:
        n = st.obj(f"edu:{e}", "hasYearsOfEducation")
        kg.rules.append(Rule(f"edu_{e}", (IN("education", e),), (RANGE("education-num", n, n),)))
    for r in ("Husband", "Wife"):
        kg.rules.append(Rule(r.lower(), (IN("relationship", r),),
                             (IN("sex", st.obj(f"rel:{r}", "impliesSex")),
                              IN("marital-status", *sorted(st.objects(f"rel:{r}", "impliesMaritalStatus")))),
                             flag=True))
    kg.rules.append(Rule("never_married", (IN("marital-status", "Never-married"),),
                         (NOTIN("relationship", "Husband", "Wife"),), flag=True))
    adv = sorted(s.split(":", 1)[1] for s in st.subjects("rdf:type", "AdvancedDegree"))
    kg.rules.append(Rule("advanced_degree", (IN("education", *adv),),
                         (RANGE("education-num", 14, 16),), flag=True))
    kg.rules.append(Rule("capital_gain_pos", (RANGE("capital-gain", 1, 99999),),
                         (RANGE("capital-loss", 0, 0),), flag=True))
    kg.rules.append(Rule("workclass_missing", (IN("workclass", "?", "Never-worked"),),
                         (IN("occupation", "?"),)))
    return kg


def load_adult(data_dir) -> Dataset:
    kw = dict(header=None, names=ADULT_COLS, skipinitialspace=True, na_values=[], keep_default_na=False)
    tr = pd.read_csv(os.path.join(data_dir, "adult.data"), **kw)
    te = pd.read_csv(os.path.join(data_dir, "adult.test"), skiprows=1, **kw)
    out = []
    for d in (tr, te):
        d = d[d["income"].astype(str).str.len() > 0].copy()
        d["income"] = d["income"].str.rstrip(".")
        for c in ADULT_COLS:
            if c in ADULT_DOMAINS:
                d[c] = d[c].astype(str)
            else:
                d[c] = d[c].astype(float)
        out.append(d.reset_index(drop=True))
    kg = build_adult_kg()

    def regression(df, ref):
        X = pd.DataFrame({
            "age": df["age"], "education_num": df["education-num"],
            "hours": df["hours-per-week"], "log_gain": np.log1p(df["capital-gain"].clip(lower=0)),
            "male": (df["sex"] == "Male").astype(float)})
        R = pd.DataFrame({"age": ref["age"], "education_num": ref["education-num"],
                          "hours": ref["hours-per-week"],
                          "log_gain": np.log1p(ref["capital-gain"].clip(lower=0))})
        for c in R:
            X[c] = (X[c] - R[c].mean()) / R[c].std()
        return X, (df["income"] == ">50K").astype(float)

    return Dataset("adult", kg, out[0], out[1], target="income", ml_drop=[],
                   aia_sensitive="marital-status",
                   aia_qis=["age", "sex", "race", "education", "occupation", "hours-per-week"],
                   regression=regression)


# =============================================================================================
# CDC Diabetes Health Indicators (BRFSS 2015)
# =============================================================================================
CDC_BINARY = ["Diabetes_binary", "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
              "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump",
              "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"]
CDC_ORDINAL = {"GenHlth": range(1, 6), "Age": range(1, 14), "Education": range(1, 7),
               "Income": range(1, 9)}
CDC_NUM = ["BMI", "MentHlth", "PhysHlth"]


def build_cdc_kg(columns) -> KnowledgeGraph:
    kg = KnowledgeGraph("cdc_diabetes", raw_columns=list(columns))
    st = kg.store
    who = [("Underweight", 12, 18), ("Normal", 19, 24), ("Overweight", 25, 29),
           ("ObeseI", 30, 34), ("ObeseII", 35, 39), ("ObeseIII", 40, 98)]
    for name, lo, hi in who:          # WHO BMI classification
        st.add(f"bmi:{name}", "rdf:type", "WHOBMIClass")
        st.add(f"bmi:{name}", "lowerBound", lo)
        st.add(f"bmi:{name}", "upperBound", hi)
    for name in ("ObeseI", "ObeseII", "ObeseIII"):
        st.add(f"bmi:{name}", "isRiskFactorFor", "Type2Diabetes")
    for code in range(10, 14):        # BRFSS _AGEG5YR codes 10..13 = 65+
        st.add(f"agegroup:{code}", "rdf:type", "SeniorAgeGroup")
    st.add("survey:MentHlth", "maxDays", 30)
    st.add("survey:PhysHlth", "maxDays", 30)

    for c in CDC_BINARY:
        kg.specs[c] = _cat(c, ["0", "1"])
    for c, dom in CDC_ORDINAL.items():
        kg.specs[c] = _cat(c, [str(v) for v in dom])
    bmi_bins = [(st.obj(f"bmi:{n}", "lowerBound"), st.obj(f"bmi:{n}", "upperBound")) for n, _, _ in who]
    kg.specs["BMI"] = _num("BMI", 12, 98, bmi_bins)
    day_bins = [(0, 0), (1, 2), (3, 7), (8, 14), (15, 29), (30, 30)]
    for c in ("MentHlth", "PhysHlth"):
        kg.specs[c] = _num(c, 0, st.obj(f"survey:{c}", "maxDays"), day_bins)

    seniors = sorted(s.split(":")[1] for s in st.subjects("rdf:type", "SeniorAgeGroup"))
    kg.rules.append(Rule("obese", (RANGE("BMI", 30, 98),), (), flag=True))
    kg.rules.append(Rule("senior", (IN("Age", *seniors),), (), flag=True))
    kg.rules.append(Rule("cardiometabolic", (IN("HighBP", "1"), IN("HighChol", "1")), (), flag=True))
    kg.rules.append(Rule("ment_days", (), (RANGE("MentHlth", 0, 30),)))
    kg.rules.append(Rule("phys_days", (), (RANGE("PhysHlth", 0, 30),)))
    kg.rules.append(Rule("bmi_range", (), (RANGE("BMI", 12, 98),)))
    return kg


def load_cdc(data_dir, n_train=30000, n_test=15000, seed=0) -> Dataset:
    df = pd.read_csv(os.path.join(data_dir, "cdc_diabetes.csv")).drop(columns=["ID"])
    df = df.sample(n=n_train + n_test, random_state=seed).reset_index(drop=True)
    for c in CDC_BINARY + list(CDC_ORDINAL):
        df[c] = df[c].astype(int).astype(str)
    for c in CDC_NUM:
        df[c] = df[c].astype(float)
    kg = build_cdc_kg(df.columns)

    def regression(d, ref):
        cols = {"bmi": "BMI", "age": "Age", "genhlth": "GenHlth"}
        X = pd.DataFrame({k: d[v].astype(float) for k, v in cols.items()})
        for k, v in cols.items():
            r = ref[v].astype(float)
            X[k] = (X[k] - r.mean()) / r.std()
        X["highbp"] = d["HighBP"].astype(float)
        X["highchol"] = d["HighChol"].astype(float)
        return X, d["Diabetes_binary"].astype(float)

    return Dataset("cdc_diabetes", kg, df.iloc[:n_train].reset_index(drop=True),
                   df.iloc[n_train:].reset_index(drop=True), target="Diabetes_binary", ml_drop=[],
                   aia_sensitive="HighBP", aia_qis=["Age", "Sex", "BMI", "Education", "Income", "GenHlth"],
                   regression=regression)


# =============================================================================================
# IoT network traffic (UCO-style network KG)
# =============================================================================================
NAMED_PORTS = {53: "DNS", 123: "NTP", 443: "HTTPS", 80: "HTTP", 23: "TELNET", 22: "SSH",
               1883: "MQTT", 8883: "MQTTS", 9999: "KASA", 8080: "HTTP_ALT"}
PORT_RANGES = {"WELL_KNOWN": (0, 1023), "REGISTERED": (1024, 49151), "DYNAMIC": (49152, 65535)}
PORT_CLASSES = list(NAMED_PORTS.values()) + list(PORT_RANGES)

# DHCP reservation pools of the smart-home network (asset inventory in the KG)
ROLE_RANGES = {
    "gateway": ["192.168.1.1/32"],
    "camera": ["192.168.1.16/28"],          # .16-.31
    "smart_plug": ["192.168.1.32/28"],
    "motion_sensor": ["192.168.1.48/28"],
    "tag_manager": ["192.168.1.64/28"],
    "admin_laptop": ["192.168.1.80/28"],
    "home_other": ["192.168.0.0/16"],
    "cloud_aws": ["52.0.0.0/11", "54.64.0.0/11"],
    "cloud_gcp": ["34.64.0.0/10"],
    "ntp_pool": ["162.159.200.0/24"],
    "external": ["45.0.0.0/8", "91.0.0.0/8", "103.0.0.0/8", "185.0.0.0/8"],
}
ROLES = list(ROLE_RANGES)
BENIGN = ["dns_query", "dns_response", "ntp_sync", "https_telemetry", "camera_stream",
          "mqtt_publish", "lamp_toggle", "motion_alert", "admin_ssh"]
ATTACKS = ["port_scan", "syn_flood", "telnet_bruteforce", "ssh_bruteforce", "dns_tunnel"]
DEVICES = ["camera", "smart_plug", "motion_sensor", "tag_manager"]
NET_COLS = ["event", "src_ip", "dst_ip", "protocol", "src_port", "dst_port", "pkt_len",
            "duration", "bytes", "label"]


def _nets(role):
    return [ipaddress.ip_network(c) for c in ROLE_RANGES[role]]


def ip_role(ip: str) -> str:
    a = ipaddress.ip_address(ip)
    for role in ROLES:           # ordered from most to least specific
        if role == "external":
            continue
        if any(a in n for n in _nets(role)):
            return role
    return "external"


def random_ip(role, rng, n=1):
    nets = _nets(role)
    out = []
    for _ in range(n):
        net = nets[rng.integers(len(nets))]
        if net.num_addresses == 1:
            out.append(str(net.network_address))
            continue
        lo = 1 if net.num_addresses > 2 else 0
        hi = net.num_addresses - 1 if net.num_addresses > 2 else net.num_addresses
        out.append(str(net.network_address + int(rng.integers(lo, hi))))
    return out


def port_class(p: int) -> str:
    p = int(p)
    if p in NAMED_PORTS:
        return NAMED_PORTS[p]
    for k, (lo, hi) in PORT_RANGES.items():
        if lo <= p <= hi:
            return k
    return "DYNAMIC"


def random_port(cls, rng):
    inv = {v: k for k, v in NAMED_PORTS.items()}
    if cls in inv:
        return inv[cls]
    lo, hi = PORT_RANGES.get(cls, PORT_RANGES["DYNAMIC"])
    while True:
        p = int(rng.integers(lo, hi + 1))
        if p not in NAMED_PORTS:
            return p


def build_network_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph("iot_network", raw_columns=list(NET_COLS))
    st = kg.store
    for role, cidrs in ROLE_RANGES.items():          # UCO-like: uco:Host / uco:Subnet
        st.add(f"role:{role}", "rdf:type", "uco:NetworkRole")
        for c in cidrs:
            st.add(f"role:{role}", "hasAddressRange", c)
    for p, name in NAMED_PORTS.items():
        st.add(f"port:{p}", "rdf:type", f"portClass:{name}")
    for name, (lo, hi) in PORT_RANGES.items():
        st.add(f"portClass:{name}", "lowerBound", lo)
        st.add(f"portClass:{name}", "upperBound", hi)
    for e in BENIGN:
        st.add(f"event:{e}", "rdf:type", "uco:BenignNetworkEvent")
    for e in ATTACKS:
        st.add(f"event:{e}", "rdf:type", "uco:AttackPattern")

    kg.specs["event"] = _cat("event", BENIGN + ATTACKS)
    kg.specs["protocol"] = _cat("protocol", ["TCP", "UDP"])
    kg.specs["label"] = _cat("label", ["benign", "attack"])
    kg.specs["src_ip"] = ColumnSpec("src_ip", "cat")       # raw IPs: no finite public domain
    kg.specs["dst_ip"] = ColumnSpec("dst_ip", "cat")
    kg.specs["src_port"] = _num("src_port", 0, 65535, [(0, 1023), (1024, 49151), (49152, 65535)])
    kg.specs["dst_port"] = _num("dst_port", 0, 65535, [(0, 1023), (1024, 49151), (49152, 65535)])
    kg.specs["pkt_len"] = _num("pkt_len", 40, 1500, [(40, 64), (65, 128), (129, 256), (257, 512),
                                                     (513, 1024), (1025, 1500)])
    kg.specs["duration"] = _num("duration", 0.0, 300.0, [(0, 0.01), (0.01, 0.1), (0.1, 1), (1, 10),
                                                         (10, 300)], integer=False)
    kg.specs["bytes"] = _num("bytes", 40, 6e7, [(40, 128), (129, 1024), (1025, 8192), (8193, 65536),
                                                (65537, 1048576), (1048577, 6e7)])

    def gen_ip(s):
        return np.array([ip_role(ip) for ip in s.astype(str)])

    def sample_ip(roles, rng):
        return np.array([random_ip(r, rng)[0] for r in roles], dtype=object)

    def gen_port(s):
        return np.array([port_class(p) for p in pd.to_numeric(s).astype(int)])

    def sample_port(classes, rng):
        return np.array([random_port(c, rng) for c in classes], dtype=float)

    for side in ("src", "dst"):
        kg.generalisers.append(Generaliser(f"{side}_ip", f"{side}_role", ROLES, gen_ip, sample_ip))
        kg.generalisers.append(Generaliser(f"{side}_port", f"{side}_port_class", PORT_CLASSES,
                                           gen_port, sample_port))

    R, F = kg.rules, True
    tcp, udp = IN("protocol", "TCP"), IN("protocol", "UDP")
    benign, attack = IN("label", "benign"), IN("label", "attack")
    home = ("camera", "smart_plug", "motion_sensor", "tag_manager", "admin_laptop")
    R.append(Rule("dns_query", (IN("event", "dns_query"),),
                  (udp, IN("dst_port_class", "DNS"), IN("dst_role", "gateway"),
                   IN("src_port_class", "DYNAMIC"), IN("src_role", *home), benign,
                   RANGE("pkt_len", 40, 128)), F))
    R.append(Rule("dns_response", (IN("event", "dns_response"),),
                  (udp, IN("src_port_class", "DNS"), IN("src_role", "gateway"),
                   IN("dst_port_class", "DYNAMIC"), IN("dst_role", *home), benign), F))
    R.append(Rule("ntp_sync", (IN("event", "ntp_sync"),),
                  (udp, IN("dst_port_class", "NTP"), IN("dst_role", "ntp_pool"), benign), F))
    R.append(Rule("https", (IN("event", "https_telemetry", "camera_stream"),),
                  (tcp, IN("dst_port_class", "HTTPS"), IN("dst_role", "cloud_aws", "cloud_gcp"), benign), F))
    R.append(Rule("mqtt", (IN("event", "mqtt_publish"),),
                  (tcp, IN("dst_port_class", "MQTT", "MQTTS"), IN("dst_role", "cloud_aws"), benign), F))
    R.append(Rule("lamp_toggle", (IN("event", "lamp_toggle"),),
                  (tcp, IN("dst_port_class", "KASA"), IN("src_role", "tag_manager"),
                   IN("dst_role", "smart_plug"), benign), F))
    R.append(Rule("motion_alert", (IN("event", "motion_alert"),),
                  (tcp, IN("dst_port_class", "HTTP_ALT"), IN("src_role", "motion_sensor"),
                   IN("dst_role", "tag_manager"), benign), F))
    R.append(Rule("admin_ssh", (IN("event", "admin_ssh"),),
                  (tcp, IN("dst_port_class", "SSH"), IN("src_role", "admin_laptop"), benign), F))
    R.append(Rule("port_scan", (IN("event", "port_scan"),),
                  (tcp, IN("src_role", "external"), attack, RANGE("pkt_len", 40, 64)), F))
    R.append(Rule("syn_flood", (IN("event", "syn_flood"),),
                  (tcp, IN("dst_port_class", "HTTP"), IN("src_role", "external"), attack,
                   RANGE("pkt_len", 40, 64)), F))
    R.append(Rule("telnet_bruteforce", (IN("event", "telnet_bruteforce"),),
                  (tcp, IN("dst_port_class", "TELNET"), IN("src_role", "external"), attack), F))
    R.append(Rule("ssh_bruteforce", (IN("event", "ssh_bruteforce"),),
                  (tcp, IN("dst_port_class", "SSH"), IN("src_role", "external"), attack), F))
    R.append(Rule("dns_tunnel", (IN("event", "dns_tunnel"),),
                  (udp, IN("dst_port_class", "DNS"), IN("dst_role", "gateway"), attack,
                   RANGE("pkt_len", 257, 512)), F))
    # global protocol / direction rules (the "DNS never flows gateway -> home as a request" example)
    R.append(Rule("gateway_source", (IN("src_role", "gateway"),), (IN("event", "dns_response"),)))
    R.append(Rule("udp_events", (udp,), (IN("event", "dns_query", "dns_response", "ntp_sync", "dns_tunnel"),)))
    R.append(Rule("attack_label", (attack,), (IN("event", *ATTACKS),)))
    R.append(Rule("benign_label", (benign,), (IN("event", *BENIGN),)))
    return kg


def simulate_network(n, rng, ip_pool):
    """Simulated smart-home capture (one row = one flow)."""
    probs = np.array([.18, .17, .05, .15, .08, .10, .05, .05, .02, .05, .04, .03, .02, .01])
    events = rng.choice(BENIGN + ATTACKS, size=n, p=probs / probs.sum())
    U = lambda a, b: float(rng.uniform(a, b))
    dyn = lambda: int(rng.integers(49152, 65536))
    rows = []
    for e in events:
        dev = DEVICES[rng.integers(4)]
        if e == "dns_query":
            s, d, pr, sp, dp, ln, du = ip_pool[rng.choice(DEVICES + ["admin_laptop"])], ip_pool["gateway"], "UDP", dyn(), 53, int(U(60, 110)), U(0, .005)
        elif e == "dns_response":
            s, d, pr, sp, dp, ln, du = ip_pool["gateway"], ip_pool[rng.choice(DEVICES + ["admin_laptop"])], "UDP", 53, dyn(), int(U(80, 300)), U(0, .005)
        elif e == "ntp_sync":
            s, d, pr, sp, dp, ln, du = ip_pool[dev], rng.choice(ip_pool["ntp"]), "UDP", dyn(), 123, int(rng.choice([76, 90])), U(0, .05)
        elif e == "https_telemetry":
            s, d, pr, sp, dp, ln, du = ip_pool[dev], rng.choice(ip_pool["aws"] + ip_pool["gcp"]), "TCP", dyn(), 443, int(U(200, 1500)), float(rng.lognormal(0, 1))
        elif e == "camera_stream":
            s, d, pr, sp, dp, ln, du = ip_pool["camera"], rng.choice(ip_pool["aws"]), "TCP", dyn(), 443, int(U(1100, 1500)), U(10, 300)
        elif e == "mqtt_publish":
            s, d, pr, sp, dp, ln, du = ip_pool[rng.choice(["motion_sensor", "tag_manager"])], rng.choice(ip_pool["aws"]), "TCP", dyn(), int(rng.choice([8883, 1883], p=[.8, .2])), int(U(100, 400)), U(.01, 1)
        elif e == "lamp_toggle":
            s, d, pr, sp, dp, ln, du = ip_pool["tag_manager"], ip_pool["smart_plug"], "TCP", dyn(), 9999, int(U(100, 200)), U(.01, .5)
        elif e == "motion_alert":
            s, d, pr, sp, dp, ln, du = ip_pool["motion_sensor"], ip_pool["tag_manager"], "TCP", dyn(), 8080, int(U(150, 350)), U(.01, .5)
        elif e == "admin_ssh":
            s, d, pr, sp, dp, ln, du = ip_pool["admin_laptop"], ip_pool[rng.choice(["camera", "tag_manager"])], "TCP", dyn(), 22, int(U(80, 600)), U(5, 300)
        elif e == "port_scan":
            s, d, pr, sp, dp, ln, du = rng.choice(ip_pool["attackers"]), ip_pool[dev], "TCP", dyn(), int(rng.integers(1, 1024)), int(U(40, 60)), U(0, .005)
        elif e == "syn_flood":
            s, d, pr, sp, dp, ln, du = rng.choice(ip_pool["attackers"]), ip_pool["camera"], "TCP", int(rng.integers(1024, 65536)), 80, int(U(40, 60)), U(0, .001)
        elif e == "telnet_bruteforce":
            s, d, pr, sp, dp, ln, du = rng.choice(ip_pool["attackers"]), ip_pool[rng.choice(["camera", "smart_plug"])], "TCP", dyn(), 23, int(U(60, 120)), U(.5, 5)
        elif e == "ssh_bruteforce":
            s, d, pr, sp, dp, ln, du = rng.choice(ip_pool["attackers"]), ip_pool[rng.choice(["camera", "tag_manager", "admin_laptop"])], "TCP", dyn(), 22, int(U(80, 200)), U(1, 10)
        else:  # dns_tunnel from a compromised smart plug
            s, d, pr, sp, dp, ln, du = ip_pool["smart_plug"], ip_pool["gateway"], "UDP", dyn(), 53, int(U(300, 512)), U(0, .01)
        if dp == 80 and e == "syn_flood" and sp in NAMED_PORTS:
            sp = 40000
        pkts = 1 if du < 0.01 else int(max(1, du * rng.uniform(5, 50)))
        b = int(min(6e7, max(40, ln * pkts * (rng.uniform(50, 200) if e == "camera_stream" else 1))))
        rows.append((e, s, d, pr, sp, dp, ln, round(du, 5), b, "attack" if e in ATTACKS else "benign"))
    df = pd.DataFrame(rows, columns=NET_COLS)
    for c in ("src_port", "dst_port", "pkt_len", "duration", "bytes"):
        df[c] = df[c].astype(float)
    return df


def load_network(n_train=30000, n_test=10000, seed=7) -> Dataset:
    rng = np.random.default_rng(seed)
    pool = {r: random_ip(r, rng)[0] for r in ("camera", "smart_plug", "motion_sensor",
                                              "tag_manager", "admin_laptop")}
    pool["gateway"] = "192.168.1.1"
    pool["aws"] = random_ip("cloud_aws", rng, 12)
    pool["gcp"] = random_ip("cloud_gcp", rng, 6)
    pool["ntp"] = random_ip("ntp_pool", rng, 4)
    pool["attackers"] = random_ip("external", rng, 40)
    df = simulate_network(n_train + n_test, rng, pool)
    kg = build_network_kg()

    def featurize(d):
        d = d.copy()
        for side in ("src_ip", "dst_ip"):
            oct_ = d[side].astype(str).str.split(".", expand=True)
            for k in range(4):
                d[f"{side}_o{k}"] = pd.to_numeric(oct_[k], errors="coerce").fillna(0)
            d = d.drop(columns=[side])
        return d

    def regression(d, ref):
        cols = {"log_len": "pkt_len", "log_dur": "duration", "log_bytes": "bytes"}
        X = pd.DataFrame({k: np.log1p(d[v].astype(float).clip(lower=0)) for k, v in cols.items()})
        for k, v in cols.items():
            r = np.log1p(ref[v].astype(float).clip(lower=0))
            X[k] = (X[k] - r.mean()) / r.std()
        X["udp"] = (d["protocol"] == "UDP").astype(float)
        return X, (d["label"] == "attack").astype(float)

    return Dataset("iot_network", kg, df.iloc[:n_train].reset_index(drop=True),
                   df.iloc[n_train:].reset_index(drop=True), target="event", ml_drop=["label"],
                   aia_sensitive="src_ip", aia_qis=["dst_ip", "protocol", "dst_port", "pkt_len", "duration"],
                   regression=regression, featurize=featurize)


def load(name, data_dir):
    if name == "adult":
        return load_adult(data_dir)
    if name == "cdc_diabetes":
        return load_cdc(data_dir)
    if name == "iot_network":
        return load_network()
    if name == "bank":
        return load_bank(data_dir)
    raise ValueError(name)


# =============================================================================================
# UCI Bank Marketing (Moro et al., 2014) - real-world example used in RUNNER.md
# =============================================================================================
BANK_DOMAINS = {
    "job": ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
            "self-employed", "services", "student", "technician", "unemployed", "unknown"],
    "marital": ["divorced", "married", "single"],
    "education": ["primary", "secondary", "tertiary", "unknown"],
    "default": ["no", "yes"], "housing": ["no", "yes"], "loan": ["no", "yes"],
    "contact": ["cellular", "telephone", "unknown"],
    "month": ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "poutcome": ["failure", "other", "success", "unknown"],
    "y": ["no", "yes"],
}


def build_bank_kg(columns) -> KnowledgeGraph:
    kg = KnowledgeGraph("bank", raw_columns=list(columns))
    st = kg.store
    days_in_month = {"jan": 31, "feb": 29, "mar": 31, "apr": 30, "may": 31, "jun": 30, "jul": 31,
                     "aug": 31, "sep": 30, "oct": 31, "nov": 30, "dec": 31}
    for m, n in days_in_month.items():
        st.add(f"month:{m}", "rdf:type", "CalendarMonth")
        st.add(f"month:{m}", "maxDays", n)
    st.add("campaign:pdays", "noPriorContactValue", -1)
    for o in ("failure", "other", "success"):
        st.add(f"poutcome:{o}", "rdf:type", "PriorCampaignOutcome")
    st.add("poutcome:unknown", "rdf:type", "NoPriorCampaign")

    for c, dom in BANK_DOMAINS.items():
        kg.specs[c] = _cat(c, dom)
    kg.specs["age"] = _num("age", 18, 95, [(18, 24), (25, 34), (35, 44), (45, 54), (55, 64), (65, 95)])
    kg.specs["balance"] = _num("balance", -8019, 102127, [(-8019, -1), (0, 0), (1, 500), (501, 2000),
                                                          (2001, 10000), (10001, 102127)])
    kg.specs["day"] = _num("day", 1, 31, [(1, 7), (8, 14), (15, 21), (22, 28), (29, 29), (30, 30), (31, 31)])
    kg.specs["duration"] = _num("duration", 0, 4918, [(0, 60), (61, 180), (181, 300), (301, 600), (601, 4918)])
    kg.specs["campaign"] = _num("campaign", 1, 63, [(1, 1), (2, 2), (3, 5), (6, 63)])
    kg.specs["pdays"] = _num("pdays", -1, 871, [(-1, -1), (0, 30), (31, 90), (91, 180), (181, 365), (366, 871)])
    kg.specs["previous"] = _num("previous", 0, 275, [(0, 0), (1, 1), (2, 3), (4, 10), (11, 275)])

    prior = sorted(s.split(":")[1] for s in st.subjects("rdf:type", "PriorCampaignOutcome"))
    none_ = st.obj("campaign:pdays", "noPriorContactValue")
    kg.rules.append(Rule("never_contacted", (RANGE("pdays", none_, none_),),
                         (RANGE("previous", 0, 0), IN("poutcome", "unknown")), flag=True))
    kg.rules.append(Rule("no_previous", (RANGE("previous", 0, 0),), (RANGE("pdays", none_, none_),)))
    kg.rules.append(Rule("prior_outcome", (IN("poutcome", *prior),),
                         (RANGE("previous", 1, 275), RANGE("pdays", 0, 871)), flag=True))
    for m, n in days_in_month.items():
        if n < 31:
            kg.rules.append(Rule(f"days_{m}", (IN("month", m),), (RANGE("day", 1, n),)))
    return kg


def load_bank(data_dir, n_train=30000, seed=0) -> Dataset:
    df = pd.read_csv(os.path.join(data_dir, "bank-full.csv"), sep=";")
    for c in df.columns:
        df[c] = df[c].astype(str) if c in BANK_DOMAINS else df[c].astype(float)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    kg = build_bank_kg(df.columns)

    def regression(d, ref):
        X = pd.DataFrame({"age": d["age"], "log_duration": np.log1p(d["duration"].clip(lower=0)),
                          "campaign": d["campaign"]})
        R = pd.DataFrame({"age": ref["age"], "log_duration": np.log1p(ref["duration"].clip(lower=0)),
                          "campaign": ref["campaign"]})
        for c in R:
            X[c] = (X[c] - R[c].mean()) / R[c].std()
        X["prior_contact"] = (d["previous"] > 0).astype(float)
        return X, (d["y"] == "yes").astype(float)

    return Dataset("bank", kg, df.iloc[:n_train].reset_index(drop=True),
                   df.iloc[n_train:].reset_index(drop=True), target="y", ml_drop=[],
                   aia_sensitive="loan", aia_qis=["age", "job", "marital", "education", "balance"],
                   regression=regression)
