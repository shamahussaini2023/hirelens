"""Generate N fictional resumes for load-testing / demoing HireLens.

  .venv\\Scripts\\python scripts\\generate_resumes.py              # 100 resumes -> data/generated_resumes/
  .venv\\Scripts\\python scripts\\generate_resumes.py --count 20   # fewer, for a quicker demo

Why a template generator and not an LLM?
  * free and instant (no API quota spent before the real test even starts)
  * repeatable: --seed gives the exact same 100 files every time, so eval results are comparable
  * we KNOW each resume's intended level, written into labels.csv -> a bigger golden set for evals

Mix (matches real applicant pools, most are not a fit):
  strong 15%  hands-on evidence for most must-have skills of the sample JD
  medium 25%  adjacent experience (backend/ML) with some LLM work
  stuffer 15% lists every buzzword in Skills but has no supporting experience (tests the guardrail)
  weak   45%  unrelated roles (frontend, QA, data analyst, mobile...)
All people, emails and companies are fictional. GitHub handles are deliberately non-existent.
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

FIRST = ["Aarav", "Ananya", "Rohan", "Isha", "Kabir", "Meera", "Arjun", "Diya", "Vivaan", "Saanvi", "Aditya",
         "Kavya", "Reyansh", "Nisha", "Farhan", "Zoya", "Imran", "Sneha", "Nikhil", "Pooja", "Tanvi", "Rahul",
         "Lakshmi", "Suresh", "Divya", "Karthik", "Ayesha", "Joseph", "Maria", "Daniel", "Sofia", "Chen", "Lina",
         "Omar", "Fatima", "Ravi", "Neha", "Harsh", "Priyanka", "Sameer"]
LAST = ["Iyer", "Nair", "Reddy", "Kapoor", "Khan", "Das", "Menon", "Pillai", "Joshi", "Bose", "Gupta", "Shetty",
        "Rao", "Patil", "Kulkarni", "Siddiqui", "Fernandes", "Thomas", "Mathew", "Chatterjee", "Banerjee", "Malik",
        "Ahmed", "Verghese", "Naidu", "Sinha", "Mishra", "Agarwal", "Hegde", "Desai"]
COMPANIES = ["Northwind Labs", "Bluepeak Health", "Quanta Retail", "Orbit Fintech", "Lumen Logistics", "Cedar Analytics",
             "Kestrel Insurance", "Monsoon Media", "Arcadia EdTech", "Polaris Mobility", "Saffron Foods", "Vertex Telecom"]
CITIES = ["Bengaluru", "Hyderabad", "Pune", "Chennai", "Mumbai", "Delhi", "Kochi", "Remote"]
COLLEGES = ["NIT Surathkal", "VIT Vellore", "BITS Pilani", "IIIT Hyderabad", "Anna University", "Pune University",
            "Manipal Institute of Technology", "Jadavpur University"]

STRONG_BULLETS = [
    "Built a LangGraph multi-agent workflow (supervisor + {n} specialist agents) that automates {domain} reviews; cut manual effort by {p}%.",
    "Designed the RAG pipeline over {k}k documents: section-aware chunking, {emb} embeddings, {vdb} with hybrid BM25 search and re-ranking.",
    "Created a {g}-case golden dataset and LLM-as-judge evals; prompt changes are gated in CI with {obs} experiments.",
    "Deployed agent services as Docker containers on AWS ({aws}) with Postgres checkpointing for resumable workflows.",
    "Added human-in-the-loop approval and retry/fallback policies to LangChain agents handling {q}k requests a day.",
    "Wrote an MCP server exposing internal {domain} APIs as tools to agents; added auth and rate limits.",
    "Fine-tuned a {m} model with QLoRA for {domain} entity extraction (+{p}% F1).",
    "Instrumented every LLM call with {obs} tracing and per-team token cost dashboards.",
]
MEDIUM_BULLETS = [
    "Built Python/FastAPI microservices for {domain} serving {q}k requests a day.",
    "Shipped a support chatbot using OpenAI embeddings and {vdb} similarity search (no formal evaluation yet).",
    "Experimented with LangChain agents calling internal APIs in a hackathon project.",
    "Trained {mlm} models for {domain} forecasting; deployed with Docker on AWS {aws}.",
    "Maintained Airflow data pipelines and feature stores in {dw}.",
    "Prototyped prompt templates and few-shot examples for a document summariser.",
]
WEAK_ROLES = [
    ("Frontend Engineer", ["Built React and TypeScript dashboards with Storybook design systems.",
                           "Improved Lighthouse performance scores from 60 to 92.",
                           "Led the Angular to React migration for the customer portal."],
     "React, TypeScript, CSS, Next.js, Jest"),
    ("QA Engineer", ["Automated regression suites with Selenium and Cypress.",
                     "Owned release sign-off for the mobile app.",
                     "Wrote test plans for payment flows."],
     "Selenium, Cypress, Postman, JIRA, SQL"),
    ("Data Analyst", ["Built Tableau and Power BI dashboards for sales leadership.",
                      "Wrote SQL reports on Snowflake for monthly business reviews.",
                      "Ran A/B test analysis for pricing experiments."],
     "SQL, Excel, Tableau, Power BI, basic Python"),
    ("Android Developer", ["Built Kotlin and Jetpack Compose features for a food delivery app.",
                           "Reduced app crash rate by 40% using Firebase Crashlytics.",
                           "Integrated payment SDKs."],
     "Kotlin, Java, Android, Firebase, REST APIs"),
    ("Java Backend Developer", ["Developed Spring Boot REST APIs for a banking client.",
                                "Tuned Oracle queries and Hibernate mappings.",
                                "Maintained Jenkins CI pipelines."],
     "Java, Spring Boot, Oracle, Hibernate, Jenkins"),
    ("DevOps Engineer", ["Managed Kubernetes clusters and Terraform modules on Azure.",
                         "Set up Prometheus and Grafana monitoring.",
                         "Cut cloud spend by 25% with autoscaling policies."],
     "Kubernetes, Terraform, Azure, Docker, Prometheus"),
]
BUZZWORDS = ("LangGraph, LangChain, RAG, Agentic AI, Multi-agent systems, Qdrant, Pinecone, Langfuse, LLM evaluation, "
             "MCP, LoRA, QLoRA, AWS, Docker, Kubernetes, Prompt engineering, Python")
FILL = dict(domain=["insurance claim", "medical policy", "loan underwriting", "customer support", "invoice", "KYC"],
            vdb=["Qdrant", "Pinecone", "pgvector", "Weaviate"], emb=["BGE", "OpenAI", "Cohere", "E5"],
            obs=["Langfuse", "LangSmith", "Arize Phoenix"], aws=["ECS", "EKS", "Lambda", "SageMaker"],
            m=["Llama 3 8B", "Mistral 7B", "Qwen 2.5 7B"], mlm=["XGBoost", "LightGBM", "Prophet"],
            dw=["Snowflake", "BigQuery", "Redshift"])


def fill(text: str, rng: random.Random) -> str:
    vals = {k: rng.choice(v) for k, v in FILL.items()}
    vals.update(n=rng.randint(3, 6), p=rng.randint(20, 60), k=rng.randint(5, 80), g=rng.choice([150, 300, 500]),
                q=rng.randint(5, 200))
    return text.format(**vals)


def make_resume(i: int, level: str, rng: random.Random) -> tuple[str, str]:
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    slug = f"{i:03d}-{name.lower().replace(' ', '-')}"
    email = f"{name.lower().replace(' ', '.')}.{i:03d}@example.com"
    city, college = rng.choice(CITIES), rng.choice(COLLEGES)
    grad = rng.randint(2012, 2024)
    years = max(0, 2026 - grad)
    gh = f" | github.com/hirelens-demo-{i:03d}-404" if rng.random() < 0.4 else ""
    head = f"# {name}\n{email} | {city}{gh}\n\n"

    if level == "strong":
        c1, c2 = rng.sample(COMPANIES, 2)
        bullets = [fill(b, rng) for b in rng.sample(STRONG_BULLETS, 5)]
        body = (f"## Summary\nAI engineer with {years} years of Python experience, building production LLM agents and RAG systems.\n\n"
                f"## Experience\n**Senior AI Engineer, {c1}** ({2026 - min(years, 3)} - present)\n"
                + "\n".join(f"- {b}" for b in bullets[:4]) +
                f"\n\n**Backend Engineer, {c2}** ({grad} - {2026 - min(years, 3)})\n- Python microservices and Postgres.\n- {bullets[4]}\n\n"
                f"## Skills\nPython, LangGraph, LangChain, {FILL['vdb'][i % 4]}, Docker, AWS, {FILL['obs'][i % 3]}, FastAPI\n")
    elif level == "medium":
        c1, c2 = rng.sample(COMPANIES, 2)
        bullets = [fill(b, rng) for b in rng.sample(MEDIUM_BULLETS, 4)]
        body = (f"## Summary\nSoftware/ML engineer ({years} years) moving into applied LLM work.\n\n"
                f"## Experience\n**Software Engineer, {c1}** ({2026 - min(years, 4)} - present)\n"
                + "\n".join(f"- {b}" for b in bullets[:3]) +
                f"\n\n**Engineer, {c2}** ({grad} - {2026 - min(years, 4)})\n- {bullets[3]}\n\n"
                "## Skills\nPython, SQL, Docker, AWS, LangChain (basic), scikit-learn\n")
    elif level == "stuffer":
        body = ("## Summary\nPassionate GenAI enthusiast looking for AI engineer roles.\n\n"
                f"## Experience\n**Intern, {rng.choice(COMPANIES)}** (2025 - 2026)\n- Helped the team test chatbots and write prompts.\n\n"
                "## Projects\n- Followed an online tutorial to build a PDF chat app.\n\n"
                f"## Skills\n{BUZZWORDS}\n")
    else:
        role, bl, skills = rng.choice(WEAK_ROLES)
        body = (f"## Summary\n{role} with {years} years of experience.\n\n"
                f"## Experience\n**{role}, {rng.choice(COMPANIES)}** ({grad} - present)\n"
                + "\n".join(f"- {b}" for b in bl) + f"\n\n## Skills\n{skills}\n")
    return slug, head + body + f"\n## Education\nB.Tech, {college}, {grad}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/generated_resumes")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    levels = rng.choices(["strong", "medium", "stuffer", "weak"], weights=[15, 25, 15, 45], k=args.count)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "intended_level"])
        for i, level in enumerate(levels, start=1):
            slug, text = make_resume(i, level, rng)
            (out / f"{slug}.md").write_text(text, encoding="utf-8")
            w.writerow([f"{slug}.md", level])
    counts = {lv: levels.count(lv) for lv in ("strong", "medium", "stuffer", "weak")}
    print(f"Wrote {args.count} resumes to {out.resolve()}  {counts}")
    print("labels.csv records each resume's intended level (do NOT upload it, it is the answer key).")


if __name__ == "__main__":
    main()
