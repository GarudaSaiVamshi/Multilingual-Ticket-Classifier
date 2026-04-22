from __future__ import annotations

import csv
import json
from datetime import datetime
from io import StringIO

import streamlit as st

from src.infer import predict_ticket


st.set_page_config(page_title="Ticket Classifier", page_icon=":ticket:", layout="wide")

st.markdown(
    """
    <style>
    .main-title { font-size: 2rem; font-weight: 700; margin-bottom: 0.2rem; }
    .sub-title { color: #4f5d75; margin-bottom: 1rem; }
    .card { background: #f7fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">Multilingual Ticket Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">FastText-based hierarchical prediction for type, queue, and tags.</div>', unsafe_allow_html=True)

left, right = st.columns([1.2, 1], gap="large")

with left:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    subject = st.text_input("Subject", value="Cannot reset my password")
    body = st.text_area(
        "Body",
        value="I tried to reset my password multiple times but no email arrived.",
        height=220,
    )
    run = st.button("Predict Ticket", use_container_width=True, type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.write("Prediction Results")

    if run:
        with st.spinner("Running inference..."):
            try:
                pred = predict_ticket(subject, body)
                st.metric("Type", pred["type"], f"{pred['type_confidence']:.1%} confidence")
                st.metric("Queue", pred["queue"], f"{pred['queue_confidence']:.1%} confidence")

                if pred.get("queue_uncertain", False):
                    st.warning("Queue prediction is uncertain. Consider manual review.")

                st.write("Top-3 Queue Suggestions")
                for i, item in enumerate(pred.get("top_queue_candidates", []), start=1):
                    st.caption(f"{i}. {item['label']} ({item['confidence']:.1%})")

                tags = pred["tags"] if pred["tags"] else ["No tags above threshold"]
                st.write(f"Tags (threshold={pred.get('tag_threshold', 0.5):.2f})")
                for t in tags:
                    st.caption(f"- {t}")

                now = datetime.now().strftime("%Y%m%d_%H%M%S")
                export_payload = {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "subject": subject,
                    "body": body,
                    "prediction": pred,
                }
                json_data = json.dumps(export_payload, indent=2, ensure_ascii=False)

                csv_buffer = StringIO()
                writer = csv.DictWriter(
                    csv_buffer,
                    fieldnames=[
                        "timestamp",
                        "subject",
                        "body",
                        "type",
                        "type_confidence",
                        "queue",
                        "queue_confidence",
                        "queue_uncertain",
                        "tag_threshold",
                        "tags",
                        "top_queue_candidates",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "timestamp": export_payload["timestamp"],
                        "subject": subject,
                        "body": body,
                        "type": pred.get("type", ""),
                        "type_confidence": pred.get("type_confidence", ""),
                        "queue": pred.get("queue", ""),
                        "queue_confidence": pred.get("queue_confidence", ""),
                        "queue_uncertain": pred.get("queue_uncertain", ""),
                        "tag_threshold": pred.get("tag_threshold", ""),
                        "tags": " | ".join(pred.get("tags", [])),
                        "top_queue_candidates": " | ".join(
                            [
                                f"{x.get('label', '')}:{x.get('confidence', 0):.4f}"
                                for x in pred.get("top_queue_candidates", [])
                            ]
                        ),
                    }
                )

                st.write("Export Prediction")
                col_json, col_csv = st.columns(2)
                with col_json:
                    st.download_button(
                        "Download JSON",
                        data=json_data,
                        file_name=f"prediction_{now}.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                with col_csv:
                    st.download_button(
                        "Download CSV",
                        data=csv_buffer.getvalue(),
                        file_name=f"prediction_{now}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

            except Exception as exc:
                st.error(f"Failed: {exc}")
                st.info("Train first: python -m src.train --data_path aa_dataset-tickets-multi-lang-5-2-50-version.xls")
    else:
        st.info("Enter ticket text and click Predict Ticket.")

    st.markdown("</div>", unsafe_allow_html=True)
