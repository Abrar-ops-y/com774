# Data quality tests (pytest) - schema and integrity gates on the incident data
import importlib.util, pytest, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("tp", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "train_pipeline.py"))
tp = importlib.util.module_from_spec(spec); spec.loader.exec_module(tp)

@pytest.fixture(scope="module")
def df():
    return tp.load_cleaned()

def test_no_null_target(df):
    assert df["made_sla"].notna().all()

def test_no_sentinel_states(df):
    assert not (df["incident_state"].astype(str).str.strip() == "-100").any()

def test_no_whitespace_pollution(df):
    s = df["incident_state"].astype(str)
    assert not s.str.match(r"^\s+.*\s+$").any()

def test_case_normalised(df):
    states = df["incident_state"].unique()
    assert not any(s != s.title() and s.lower() == s.title().lower() for s in states)

def test_target_distributed(df):
    rate = df["made_sla"].mean()
    assert 0.3 < rate < 0.9, f"target prevalence out of range: {rate:.3f}"

def test_expected_columns(df):
    required = {"caller_id", "contact_type", "location", "category",
                "subcategory", "u_symptom", "impact", "urgency", "made_sla"}
    assert required.issubset(df.columns)
