"""
Generate the synthetic educator feedback dataset used in demo mode.

Everything here is FICTIONAL: school names, roles and comments are
invented from templates. No real people or students are represented.

Run from the project root:
    python scripts/generate_sample_data.py
"""

import random
from datetime import date
from pathlib import Path

import pandas as pd

SEED = 42  # fixed seed -> the same CSV every time (reproducible)

SCHOOLS = ["Maple Ridge Middle", "Lakeview High", "Cedar Grove Elementary", "Northfield Academy"]
ROLES = ["Teacher", "Teacher", "Teacher", "Instructional Coach", "Administrator", "Support Staff"]

# Each entry: (sentiment hint, comment). Hints only shape the mix; the app
# re-analyzes every comment itself and never reads this hint.
COMMENTS = [
    ("positive", "The professional development workshop on project-based learning was practical and I used the ideas the next week."),
    ("positive", "Our instructional coach gave clear, helpful feedback after the classroom observation."),
    ("positive", "Collaboration time with my grade-level team has been excellent this semester."),
    ("positive", "The new reading curriculum materials are well organized and students seem more engaged."),
    ("positive", "Leadership has been transparent about the schedule changes and I appreciate the communication."),
    ("positive", "Student engagement improved a lot after we started the hands-on science labs."),
    ("positive", "The mentoring program for new teachers is supportive and well run."),
    ("positive", "I love the peer observation cycle; learning from colleagues is valuable."),
    ("positive", "The updated grading rubric is clear and makes assessment more consistent."),
    ("positive", "Technology support resolved my projector issue quickly and was friendly."),
    ("positive", "The wellness day was a great idea and helped morale across the staff."),
    ("positive", "Family newsletters from the front office are clear and timely."),
    ("negative", "Too many meetings leave little time for lesson planning and grading."),
    ("negative", "The workload this quarter is overwhelming and I am staying late most days."),
    ("negative", "Wi-Fi in the east wing is unreliable and the laptops are slow, which disrupts lessons."),
    ("negative", "Professional development sessions feel repetitive and not relevant to my subject."),
    ("negative", "Communication about policy changes is often last minute and confusing."),
    ("negative", "Classroom behavior issues are increasing and we need more consistent support from administration."),
    ("negative", "We lack enough textbooks and supplies for every student in my classes."),
    ("negative", "The heating in several classrooms is broken and the building feels uncomfortable."),
    ("negative", "Testing schedules take away too much instructional time."),
    ("negative", "Staff burnout is real; I feel stressed and unsupported at times."),
    ("negative", "The new learning platform is difficult to use and training was not adequate."),
    ("negative", "Collaboration time keeps getting cancelled for coverage duties."),
    ("mixed", "The curriculum is strong, but pacing guides are unrealistic for the time we have."),
    ("mixed", "Coaching sessions are useful, however they are scheduled during my only planning period."),
    ("mixed", "Students enjoy the new devices, but the Wi-Fi often fails during class."),
    ("mixed", "Leadership listens in meetings, but follow-through on decisions is slow."),
    ("mixed", "The data dashboards are helpful, though entering assessment data takes too much time."),
    ("neutral", "It would help to have a shared calendar for school-wide events."),
    ("neutral", "Please share the agenda for staff meetings a few days in advance."),
    ("neutral", "Could we get a short guide on the new grading software?"),
    ("neutral", "Suggest adding an optional PD track for technology integration."),
]

# Skew later months toward more workload/tech complaints so the trend chart shows movement.
MONTH_WEIGHTS = {"positive": [4, 4, 3, 3, 2, 2], "negative": [1, 2, 2, 3, 4, 4], "mixed": [2, 2, 2, 2, 2, 2], "neutral": [2, 2, 2, 2, 2, 2]}


def build_dataset(n_rows: int = 150) -> pd.DataFrame:
    rng = random.Random(SEED)
    rows = []
    for i in range(1, n_rows + 1):
        hint, text = rng.choice(COMMENTS)
        month_idx = rng.choices(range(6), weights=MONTH_WEIGHTS[hint])[0]
        day = date(2026, 1 + month_idx, rng.randint(1, 28))  # Jan-Jun 2026
        rows.append(
            {
                "feedback_id": f"FB-{i:04d}",
                "date": day.isoformat(),
                "school": rng.choice(SCHOOLS),
                "role": rng.choice(ROLES),
                "feedback_text": text,
            }
        )
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["feedback_id"] = [f"FB-{i:04d}" for i in range(1, len(df) + 1)]  # IDs in date order
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "sample_feedback.csv"
    df = build_dataset()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
