import hashlib
import json
from pathlib import Path

import streamlit as st
from PIL import Image

from clf import classes, load_model, predict

CONFIDENT = 70  # % confidence needed before we commit to the top guess

ACTION_COLOURS = {"Recycle": "blue", "Compost": "green", "Reuse": "violet", "Wet waste": "green", "Special": "orange"}
BINS = {
    "wet": ("Wet waste · green bin", "green"),
    "dry": ("Dry waste · blue bin", "blue"),
}

st.set_page_config(page_title="Dont Trash Me", page_icon="♻️", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_data():
    return json.loads((Path(__file__).parent / "items.json").read_text())


DATA = get_data()
ITEMS = DATA["items"]
SOURCES = DATA["_sources"]


def show_item(key):
    item = ITEMS[key]
    with st.container(border=True):
        st.subheader(item["name"])
        bin_label, bin_colour = BINS[item["bin"]]
        st.markdown(
            f":{ACTION_COLOURS[item['action']]}-badge[{item['action']}] "
            f":{bin_colour}-badge[{bin_label}]"
        )

        st.markdown("**What to do**")
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(item["steps"], 1)))

        st.markdown("**Ideas to reuse it**")
        st.markdown("\n".join(f"- {idea}" for idea in item["reuse"]))

        st.markdown("**Carbon footprint**")
        fp = item["footprint"]
        source = SOURCES.get(fp["source"]) if fp["source"] else None
        st.markdown(fp["text"])
        if source:
            st.caption(f"Source: [{source['name']}]({source['url']})")


st.title("♻️ Dont Trash Me")
st.markdown("Show me something you're about to throw away and I'll tell you how to reuse, recycle or compost it, following India's waste segregation rules.")

upload_tab, camera_tab = st.tabs(["Upload a photo", "Take a photo"])
with upload_tab:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg", "webp"])
with camera_tab:
    snapped = st.camera_input("Point your camera at the item")

photo = snapped or uploaded

if photo is not None:
    data = photo.getvalue()
    image = Image.open(photo)
    image_id = hashlib.md5(data).hexdigest()

    with st.spinner("Looking closely..."):
        guesses = predict(get_model(), image)

    left, right = st.columns([1, 2])
    with left:
        st.image(image, width=240)

    top_key, top_conf = guesses[0]
    confident = top_conf >= CONFIDENT
    with right:
        if confident:
            st.markdown(f"This looks like **{ITEMS[top_key]['name'].lower()}**")
            st.progress(top_conf / 100, text=f"{top_conf:.0f}% sure")
            prompt = "Not right? Pick what it is:"
        else:
            st.markdown("**I'm not sure what this is.** Is it one of these?")
            prompt = "My best guesses:"
        choice = st.radio(
            prompt,
            [k for k, _ in guesses],
            index=0 if confident else None,
            format_func=lambda k: f"{ITEMS[k]['name']} ({dict(guesses)[k]:.0f}%)",
            key=f"choice-{image_id}",
        )

    if choice:
        show_item(choice)
    else:
        st.info("Pick one of the guesses above to see what to do with it. If it's none of them, I haven't learnt to recognise it yet.")

with st.expander("What can I recognise?"):
    st.markdown(", ".join(sorted(ITEMS[k]["name"] for k in classes)))

with st.expander("About this information"):
    st.markdown(DATA["_about"])
    st.markdown(
        "- **Wet waste (green bin):** food, peels, flowers, leaves and other things that rot.\n"
        "- **Dry waste (blue bin):** paper, cardboard, plastic, metal, glass, cloth. Keep it clean and dry so it can be recycled.\n"
        "- **Domestic hazardous waste:** batteries, bulbs, medicines, paint and similar. Hand these over separately."
    )
    st.caption(
        f"Rules: [{SOURCES['swm']['name']}]({SOURCES['swm']['url']}) · "
        f"[{SOURCES['pwm']['name']}]({SOURCES['pwm']['url']})"
    )
