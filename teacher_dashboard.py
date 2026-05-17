# teacher_dashboard.py
import sqlite3
import pandas as pd
import streamlit as st
import datetime

DB_PATH = "eduwand.db"


def load_answers_df():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        """
        SELECT
            created_at AS time,
            session_id,
            grade,
            topic,
            question_stem,
            user_answer,
            CASE WHEN is_correct = 1 THEN '✅ Correct' ELSE '❌ Wrong' END AS result,
            level,
            points_after,
            reason
        FROM user_answers
        ORDER BY created_at DESC
        """,
        conn,
    )
    conn.close()
    df["time"] = pd.to_datetime(df["time"])
    return df


def teacher_view():
    # metrics style
    st.markdown(
        """
        <style>
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #eee;
            border-radius: 14px;
            padding: 12px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("📊 EduWand — Teacher Dashboard")

    # welcome banner
    st.markdown(
        """
        <div style="
            background: linear-gradient(120deg, #4f46e5 0%, #6366f1 40%, #a855f7 100%);
            padding: 18px 20px;
            border-radius: 16px;
            color: white;
            margin-bottom: 1.2rem;
        ">
          <h2 style="margin: 0; font-size: 1.35rem;">👋 Welcome back, Teacher!</h2>
          <p style="margin: 6px 0 0 0; opacity: 0.9;">
            EduWand is happy to assist you today. Below are your students’ latest practice results ✨
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = load_answers_df()

    tabs = st.tabs(
        [
            "📈 Overview",
            "📋 Attempts",
            "🧑‍🎓 Sessions",
        ]
    )

    # =============== OVERVIEW ===============
    with tabs[0]:
        if df.empty:
            st.info("No attempts yet.")
        else:
            total_attempts = len(df)
            accuracy = round((df["result"] == "✅ Correct").mean() * 100, 1)
            active_sessions = df["session_id"].nunique()
            topics_count = df["topic"].nunique()
            last_activity = df["time"].max()
            max_points = df["points_after"].max() if "points_after" in df.columns else 0

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total attempts", total_attempts)
            c2.metric("Accuracy", f"{accuracy}%")
            c3.metric("Active sessions", active_sessions)
            c4.metric("Highest points", int(max_points))

            st.caption(f"🕒 Last activity: {last_activity}")

            # accuracy by topic
            st.subheader("Accuracy by topic")
            topic_stats = (
                df.groupby("topic")["result"]
                .apply(lambda s: (s == "✅ Correct").mean() * 100)
                .reset_index(name="accuracy")
                .sort_values("accuracy", ascending=False)
            )
            if not topic_stats.empty:
                st.bar_chart(topic_stats.set_index("topic"))
            else:
                st.info("Not enough data to plot topic performance.")

            # weak topics
            weak = topic_stats[topic_stats["accuracy"] < 60]
            if not weak.empty:
                st.warning("Weak topics (< 60%):")
                st.table(weak)

            # top sessions
            st.subheader("Top sessions (by points)")
            if "points_after" in df.columns:
                top_sessions = (
                    df.sort_values("points_after", ascending=False)
                    .drop_duplicates("session_id")
                    .head(5)
                )
                if not top_sessions.empty:
                    st.dataframe(
                        top_sessions[
                            ["session_id", "points_after", "topic", "time"]
                        ],
                        width="stretch",
                    )
                else:
                    st.info("No session points yet.")
            else:
                st.info("Points not available yet.")

            st.subheader("Correct vs Wrong")
            outcome_counts = df["result"].value_counts()
            st.bar_chart(outcome_counts)

    # =============== ATTEMPTS ===============
    with tabs[1]:
        st.subheader("Filter attempts")

        base_df = df.copy()

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            grade_filter = st.selectbox(
                "Grade",
                ["All"] + sorted([g for g in base_df["grade"].dropna().unique()]),
            )
        with c2:
            topic_filter = st.selectbox(
                "Topic",
                ["All"] + sorted([t for t in base_df["topic"].dropna().unique()]),
            )
        with c3:
            level_filter = st.selectbox(
                "Level",
                ["All"] + sorted([l for l in base_df["level"].dropna().unique()]),
            )
        with c4:
            today = datetime.date.today()
            date_from = st.date_input("From", today.replace(day=1))
            date_to = st.date_input("To", today)

        filtered = base_df.copy()
        if grade_filter != "All":
            filtered = filtered[filtered["grade"] == grade_filter]
        if topic_filter != "All":
            filtered = filtered[filtered["topic"] == topic_filter]
        if level_filter != "All":
            filtered = filtered[filtered["level"] == level_filter]

        filtered = filtered[
            (filtered["time"].dt.date >= date_from)
            & (filtered["time"].dt.date <= date_to)
        ]

        st.write(f"Showing **{len(filtered)}** attempts")

        show_cols = [
            "time",
            "grade",
            "topic",
            "question_stem",
            "user_answer",
            "result",
            "level",
            "points_after",
            "reason",
            "session_id",
        ]
        st.dataframe(filtered[show_cols], width="stretch")

        csv = filtered[show_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download filtered attempts (CSV)",
            data=csv,
            file_name="eduwand_attempts.csv",
            mime="text/csv",
        )

    # =============== SESSIONS ===============
    with tabs[2]:
        st.subheader("Student sessions")
        if df.empty:
            st.info("No sessions yet.")
        else:
            sessions = df["session_id"].dropna().unique().tolist()
            selected_session = st.selectbox("Select a session", sessions)

            ses_df = df[df["session_id"] == selected_session].sort_values("time")

            c1, c2, c3 = st.columns(3)
            c1.metric("Attempts in session", len(ses_df))
            c2.metric(
                "Accuracy",
                f"{round((ses_df['result'] == '✅ Correct').mean() * 100, 1)}%",
            )
            c3.metric("Topics in session", ses_df["topic"].nunique())

            st.dataframe(
                ses_df[
                    [
                        "time",
                        "grade",
                        "topic",
                        "question_stem",
                        "user_answer",
                        "result",
                        "level",
                        "points_after",
                        "reason",
                    ]
                ],
                width="stretch",
            )
