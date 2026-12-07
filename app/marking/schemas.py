"""What OnlineCampus sends to have an answer marked, and what it gets back.

Theta keeps nothing: OnlineCampus stores the verdicts, the mark schemes and the marks.
Names and texts only, never a student's name or id.
"""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

Language = Literal["en", "ar"]
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10000)]
Accepted = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
Subject = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]



class ShortMarkIn(BaseModel):
    """One short answer the rules could not decide (not an accepted answer, not a number to compare)."""

    question: QuestionText
    accepted: list[Accepted] = Field(min_length=1, max_length=10)
    # The allowed difference for number answers (7 with 0.1 accepts 6.9 to 7.1).
    tolerance: float | None = Field(None, ge=0, le=1e9)
    case_sensitive: bool = False
    answer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    subject_name: Subject | None = None
    # The language the reason is written in (the school's page language).
    language: Language = "en"


class ShortMarkOut(BaseModel):
    correct: bool
    # One sentence for the teacher.
    reason: str
    # The quick check was unsure, so a careful second check decided.
    checked_twice: bool
    model: str


# ----- a test's results in plain words (the teacher's Results page) -----------------------

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class SummaryChapter(BaseModel):
    name: Name
    percent_right: int = Field(ge=0, le=100)
    answers: int = Field(ge=0)


class SummaryDivision(BaseModel):
    name: Name
    average: int | None = Field(None, ge=200, le=800)
    # Chapters under half right in this division.
    weak_chapters: list[Name] = Field(default_factory=list, max_length=40)


class TestSummaryIn(BaseModel):
    """The figures of one class's test. No student names: only counts and chapter names."""

    test_title: Name
    subject_name: Subject | None = None
    students: int = Field(ge=0)
    sat: int = Field(ge=0)
    absent: int = Field(ge=0)
    # Scores on the 200-800 scale; 500 is the scale's middle.
    average: int | None = Field(None, ge=200, le=800)
    previous_average: int | None = Field(None, ge=200, le=800)
    lowest: int | None = Field(None, ge=200, le=800)
    highest: int | None = Field(None, ge=200, le=800)
    beginning: int = Field(0, ge=0)
    developing: int = Field(0, ge=0)
    proficient: int = Field(0, ge=0)
    advanced: int = Field(0, ge=0)
    chapters: list[SummaryChapter] = Field(default_factory=list, max_length=60)
    divisions: list[SummaryDivision] = Field(default_factory=list, max_length=40)
    odd_questions: int = Field(0, ge=0)
    language: Language = "en"


class TestSummaryOut(BaseModel):
    """The summary in blocks: one headline, up to two good points and two points to watch,
    and one teaching tip. `summary` is the same as plain text (all blocks joined)."""

    headline: str = ""
    went_well: list[str] = Field(default_factory=list)
    needs_attention: list[str] = Field(default_factory=list)
    tip: str = ""
    summary: str
    model: str

# ----- one student's progress in a teacher's words (the Student Report) -------------------

Level = Literal["beginning", "developing", "proficient", "advanced"]


class CommentTest(BaseModel):
    score: int = Field(ge=200, le=800)
    level: Level | None = None


class StudentCommentIn(BaseModel):
    """One student's results in a class + subject. No name: the reply says [NAME]."""

    subject_name: Subject | None = None
    # Oldest first; scores on the 200-800 scale.
    tests: list[CommentTest] = Field(min_length=1, max_length=40)
    latest_level: Level | None = None
    strengths: list[Name] = Field(default_factory=list, max_length=20)
    focus: list[Name] = Field(default_factory=list, max_length=20)
    language: Language = "en"


class StudentCommentOut(BaseModel):
    comment: str
    model: str


# ----- one student's year for the teacher or principal (the Student Analysis page) ---------

Percent = Annotated[float, Field(ge=0, le=100)]
Days = Annotated[float, Field(ge=0, le=400)]  # half days count as 0.5
Count = Annotated[int, Field(ge=0)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, max_length=200)]


class AnalysisMonth(BaseModel):
    # As the page shows it: "June 2026".
    name: Name
    # Present out of the marked days; None when nothing was marked.
    percent: Percent | None = None
    absent: Days = 0
    late: Days = 0


class AnalysisAttendance(BaseModel):
    marked_days: Days = 0
    present: Days = 0
    absent: Days = 0
    # A late day is also a present day.
    late: Days = 0
    percent: Percent | None = None
    # Oldest first.
    months: list[AnalysisMonth] = Field(default_factory=list, max_length=14)


class AnalysisSubject(BaseModel):
    name: Name
    # None when the student has no mark in this subject.
    percent: Percent | None = None
    class_average: Percent | None = None


class AnalysisExam(BaseModel):
    name: Name
    subjects: list[AnalysisSubject] = Field(default_factory=list, max_length=40)


class AnalysisYearMark(BaseModel):
    # "2025-2026"
    year: Name
    percent: Percent


class AnalysisPastSubject(BaseModel):
    name: Name
    # Final exam averages, oldest first.
    years: list[AnalysisYearMark] = Field(default_factory=list, max_length=12)


class AnalysisEvent(BaseModel):
    """An incident or a contact with the parents: its type and date, never what was written about it."""

    type: Name
    on: date | None = None


class AnalysisAchievement(BaseModel):
    name: Name
    # "First", "Participant"
    result: Label | None = None
    # "School", "State"
    level: Label | None = None


class AnalysisExtraCurricular(BaseModel):
    name: Name
    prize: Label | None = None


class AnalysisSkill(BaseModel):
    name: Name
    grade: Label
    # "June 2026"
    month: Label | None = None


class AnalysisParents(BaseModel):
    """How often the school and the parents were in touch. Information, never a score."""

    app_logins: Count = 0
    web_logins: Count = 0
    leave_requests: Count = 0
    early_exits: Count = 0
    contacts: list[AnalysisEvent] = Field(default_factory=list, max_length=100)


class AnalysisAdaptive(BaseModel):
    """The student's adaptive test results in one subject."""

    subject_name: Name
    score: int | None = Field(None, ge=200, le=800)
    level: Level | None = None
    strengths: list[Name] = Field(default_factory=list, max_length=20)
    focus: list[Name] = Field(default_factory=list, max_length=20)


class StudentAnalysisIn(BaseModel):
    """One student's figures for the academic year. No name: the reply says [NAME].

    normal: only the attendance and this year's marks are read.
    deep: everything below is read too. Whatever is empty is left out.
    """

    depth: Literal["normal", "deep"] = "normal"
    # "Class 5": the student's level, so that the advice fits the age.
    class_name: Label | None = None
    # The day the figures were read.
    today: date | None = None
    attendance: AnalysisAttendance = Field(default_factory=AnalysisAttendance)
    student_average: Percent | None = None
    class_average: Percent | None = None
    # Published exams of this year, oldest first.
    exams: list[AnalysisExam] = Field(default_factory=list, max_length=30)

    # ----- deep only -----
    past_years: list[AnalysisPastSubject] = Field(default_factory=list, max_length=40)
    incidents: list[AnalysisEvent] = Field(default_factory=list, max_length=100)
    achievements: list[AnalysisAchievement] = Field(default_factory=list, max_length=60)
    extra_curricular: list[AnalysisExtraCurricular] = Field(default_factory=list, max_length=60)
    skills: list[AnalysisSkill] = Field(default_factory=list, max_length=200)
    # None when the student has no linked parent account and no contact was logged.
    parents: AnalysisParents | None = None
    adaptive: list[AnalysisAdaptive] = Field(default_factory=list, max_length=20)

    language: Language = "en"

    @model_validator(mode="after")
    def _has_figures(self) -> "StudentAnalysisIn":
        figures = self.attendance.marked_days > 0 or bool(self.exams)
        if self.depth == "deep":
            figures = figures or any(
                (self.past_years, self.incidents, self.achievements, self.extra_curricular, self.skills, self.adaptive))
        if not figures:
            raise ValueError("There are no figures to analyse yet.")
        return self


class StudentAnalysisOut(BaseModel):
    """normal: the summary alone. deep: the summary and the three lists.
    Everything is empty when Claude declined."""

    summary: str
    problems: list[str] = Field(default_factory=list)
    possible_reasons: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)
    model: str
