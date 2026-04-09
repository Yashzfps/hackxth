"""
dashboard.py
============
Real-time Streamlit dashboard for the AI Traffic Signal Control System.

Run with:
    streamlit run src/dashboard.py

The dashboard polls a shared :class:`DashboardState` object that is updated
by the main processing loop (main.py) via a thread-safe queue.

Features
--------
- 4 × lane panels: video frame, signal icon, stats.
- Active green lane highlight.
- Ambulance alert banner.
- Decision log table.
- RL training metrics chart (episode rewards).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# State shared between processing thread and dashboard UI
# ---------------------------------------------------------------------------

@dataclass
class LaneDashboardData:
    lane_id: int
    lane_name: str
    vehicle_count: int = 0
    density: float = 0.0
    ambulance_present: bool = False
    signal_state: str = "red"       # "red" | "green" | "yellow"
    green_timer: float = 0.0
    priority_score: float = 0.0
    wait_time: float = 0.0
    frame: Optional[np.ndarray] = None   # latest annotated frame (BGR)


@dataclass
class DashboardState:
    """Thread-safe container for dashboard data."""
    lanes: List[LaneDashboardData] = field(default_factory=list)
    active_green_lane: int = 0
    total_decisions: int = 0
    uptime_seconds: float = 0.0
    mode: str = "rule_based"
    decision_log: List[dict] = field(default_factory=list)
    rl_rewards: List[float] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update_lane(self, data: LaneDashboardData) -> None:
        with self._lock:
            while len(self.lanes) <= data.lane_id:
                self.lanes.append(
                    LaneDashboardData(
                        lane_id=len(self.lanes),
                        lane_name=f"Lane {len(self.lanes)}",
                    )
                )
            self.lanes[data.lane_id] = data

    def snapshot(self) -> "DashboardState":
        """Return a shallow copy for safe reading from the UI thread."""
        with self._lock:
            import copy
            return copy.copy(self)


def build_dashboard(state: DashboardState) -> None:
    """
    Build and run the Streamlit dashboard.

    This function is called from the main entry point when the dashboard
    mode is selected.  It blocks until the Streamlit process ends.

    Note: Streamlit manages its own event loop; call this from the main
    thread or from a dedicated thread.
    """
    # We import streamlit here so the rest of the project works without it
    try:
        import streamlit as st  # type: ignore
    except ImportError:
        logger.error("Streamlit not installed – run: pip install streamlit")
        return

    st.set_page_config(
        page_title="AI Traffic Signal Control",
        page_icon="🚦",
        layout="wide",
    )

    # ── CSS tweaks ───────────────────────────────────────────────────────
    st.markdown(
        """
        <style>
        .signal-green  { color: #00cc44; font-size: 2rem; }
        .signal-red    { color: #cc0000; font-size: 2rem; }
        .signal-yellow { color: #ffcc00; font-size: 2rem; }
        .ambulance-alert { background: #ff4444; color: white;
                           padding: 0.5rem 1rem; border-radius: 8px;
                           font-weight: bold; text-align: center; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🚦 AI-Based Intelligent Traffic Signal Control System")

    # ── Auto-refresh placeholder ─────────────────────────────────────────
    refresh_placeholder = st.empty()

    while True:
        snap = state.snapshot()

        with refresh_placeholder.container():
            # ── Header metrics ───────────────────────────────────────────
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Active Green Lane", f"Lane {snap.active_green_lane}")
            h2.metric("Control Mode", snap.mode.replace("_", " ").title())
            h3.metric("Total Decisions", snap.total_decisions)
            h4.metric("Uptime", f"{snap.uptime_seconds:.0f} s")

            # ── Ambulance alert banner ───────────────────────────────────
            ambu_lanes = [
                l.lane_name for l in snap.lanes if l.ambulance_present
            ]
            if ambu_lanes:
                st.markdown(
                    f'<div class="ambulance-alert">🚨 AMBULANCE DETECTED in: '
                    f'{", ".join(ambu_lanes)}</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("---")

            # ── Lane panels ──────────────────────────────────────────────
            cols = st.columns(len(snap.lanes) or 4)
            for idx, (col, lane) in enumerate(
                zip(cols, snap.lanes or [LaneDashboardData(i, f"Lane {i}") for i in range(4)])
            ):
                with col:
                    # Signal indicator
                    sig_icon = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(
                        lane.signal_state, "⚫"
                    )
                    active_marker = " ← ACTIVE" if idx == snap.active_green_lane else ""
                    st.subheader(f"{sig_icon} {lane.lane_name}{active_marker}")

                    # Video frame
                    if lane.frame is not None:
                        import cv2  # type: ignore
                        rgb = cv2.cvtColor(lane.frame, cv2.COLOR_BGR2RGB)
                        st.image(rgb, use_column_width=True)
                    else:
                        st.info("No video feed")

                    # Stats
                    st.metric("Vehicles", lane.vehicle_count)
                    st.metric("Density", f"{lane.density * 100:.1f} %")
                    st.metric("Wait Time", f"{lane.wait_time:.1f} s")
                    if lane.signal_state == "green":
                        st.metric("⏱ Green Timer", f"{lane.green_timer:.1f} s")
                    st.metric("Priority Score", f"{lane.priority_score:.3f}")

                    if lane.ambulance_present:
                        st.error("🚨 AMBULANCE")

            st.markdown("---")

            # ── Decision log ─────────────────────────────────────────────
            if snap.decision_log:
                import pandas as pd  # type: ignore
                st.subheader("📋 Recent Signal Decisions")
                df = pd.DataFrame(snap.decision_log[-20:])
                st.dataframe(df, use_container_width=True)

            # ── RL training chart ────────────────────────────────────────
            if snap.rl_rewards:
                import pandas as pd  # type: ignore
                st.subheader("📈 RL Training Rewards")
                df_r = pd.DataFrame(
                    {"Episode": range(1, len(snap.rl_rewards) + 1),
                     "Reward": snap.rl_rewards}
                )
                st.line_chart(df_r.set_index("Episode"))

        time.sleep(0.5)


# ---------------------------------------------------------------------------
# Standalone entry-point (streamlit run src/dashboard.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Demo mode: populate with random data
    demo_state = DashboardState()
    import random

    for i in range(4):
        demo_state.update_lane(
            LaneDashboardData(
                lane_id=i,
                lane_name=["North", "South", "East", "West"][i],
                vehicle_count=random.randint(0, 15),
                density=random.random(),
                ambulance_present=(i == 2),
                signal_state=["red", "green", "red", "red"][i],
                green_timer=15.0 if i == 1 else 0.0,
                priority_score=round(random.random() * 5, 3),
                wait_time=random.uniform(0, 60),
            )
        )
    demo_state.active_green_lane = 1
    demo_state.mode = "rl_agent"
    demo_state.rl_rewards = [random.uniform(-50, 10) for _ in range(100)]

    build_dashboard(demo_state)
