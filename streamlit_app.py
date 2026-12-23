"""Menjalankan UI Flask FreshScan AI di dalam Streamlit (tanpa server Flask terpisah)."""
import base64
import io
import re
import uuid
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from app import app as flask_app

ROOT = Path(__file__).resolve().parent
bridge = components.declare_component("freshscan_ui", path=str(ROOT / "st_ui"))

st.set_page_config(page_title="FreshScan AI", page_icon="🍎", layout="wide")
st.markdown("""<style>
header[data-testid="stHeader"], footer {display:none;}
.block-container {padding:0; max-width:100%;}
[data-testid="stVerticalBlock"] {gap:0;}
iframe {display:block; height:100vh !important;}
</style>""", unsafe_allow_html=True)

state = st.session_state
if "client" not in state:
    state.client = flask_app.test_client()


def render(path):
    """Ambil halaman dari Flask, lalu satukan CSS, JS, dan grafik ke dalamnya."""
    client = state.client
    html = client.get(path).get_data(as_text=True)
    scripts = []

    def asset(url):
        return client.get(url).get_data(as_text=True)

    def take_script(match):
        scripts.append(f"<script>{asset(match.group(1))}</script>")
        return ""

    def image(match):
        res = client.get(match.group(1))
        data = base64.b64encode(res.data).decode("ascii")
        return f'src="data:{res.mimetype};base64,{data}"'

    html = re.sub(r'<link rel="stylesheet" href="(/static/[^"]+)">',
                  lambda m: f"<style>{asset(m.group(1))}</style>", html)
    html = re.sub(r'<script src="(/static/[^"]+)"[^>]*></script>', take_script, html)
    html = re.sub(r'src="(/plots/[^"]+)"', image, html)
    return html.replace("</body>", "".join(scripts) + "</body>")


def handle(req):
    """Teruskan permintaan dari browser ke route Flask."""
    kwargs = {"method": req["method"]}
    if req.get("fields") is not None:
        data = {}
        for name, value in req["fields"]:
            data[name] = value
        for f in req["files"]:
            data[f["field"]] = (io.BytesIO(base64.b64decode(f["b64"])), f["name"], f["type"])
        kwargs.update(data=data, content_type="multipart/form-data")
    res = state.client.open(req["path"], **kwargs)
    return {"id": req["id"], "status": res.status_code, "type": res.content_type,
            "body": base64.b64encode(res.data).decode("ascii")}


if "page" not in state:
    state.page = {"id": uuid.uuid4().hex, "html": render("/")}

request = bridge(page=state.page, response=state.get("response"), key="ui", default=None)

if request and request["id"] != state.get("last_id"):
    state.last_id = request["id"]
    if request.get("navigate"):
        state.page = {"id": uuid.uuid4().hex, "html": render(request["path"])}
    else:
        state.response = handle(request)
    st.rerun()
