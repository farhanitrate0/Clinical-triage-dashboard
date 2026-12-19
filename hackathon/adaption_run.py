"""Drive Adaption from the command line, one step at a time.

Run from the repository root:

    python hackathon/adaption_run.py upload              # free: raw upload of the seeds
    python hackathon/adaption_run.py estimate ROWS       # free: price an augmentation
    python hackathon/adaption_run.py augment ROWS        # PAID: generate ROWS similar rows
    python hackathon/adaption_run.py download            # fetch the grown dataset
    python hackathon/adaption_run.py train               # PAID: start AutoScientist
    python hackathon/adaption_run.py wait                # wait for the run, fetch weights

Keys come from the environment or from `api.env` in the folder above the repository
(never from a file inside it). State (dataset and run IDs) is kept in
hackathon/run/state.json, which is gitignored. Every paid step first prints its
estimate and refuses to run if it would take total spend above MAX_CREDITS.
"""

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
RUN = HERE / "run"
STATE = RUN / "state.json"
ENV_FILE = ROOT.parent / "api.env"

MAX_CREDITS = float(os.environ.get("MAX_CREDITS", "1100"))
MODEL = os.environ.get("ADAPTION_MODEL", "Qwen/Qwen3.5-2B")


def load_env() -> None:
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save(**changes) -> dict:
    RUN.mkdir(exist_ok=True)
    current = {**state(), **changes}
    STATE.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return current


def spent_so_far() -> float:
    return float(state().get("credits_committed", 0.0))


def guard(estimate: float, available: float | None) -> None:
    total = spent_so_far() + estimate
    print(
        f"estimate {estimate:.0f} credits; committed so far {spent_so_far():.0f}; "
        f"available {available}; cap {MAX_CREDITS:.0f}"
    )
    if total > MAX_CREDITS:
        raise SystemExit(
            f"Refusing: {total:.0f} would exceed the cap of {MAX_CREDITS:.0f}"
        )
    if available is not None and estimate > available:
        raise SystemExit("Refusing: estimate is above the available credits")


def seed_csv() -> Path:
    """Two columns, text and response: the prompt and the exact JSON answer."""
    RUN.mkdir(exist_ok=True)
    source = HERE / "data" / "seed_train.csv"
    path = RUN / "seed_for_upload.csv"
    with (
        open(source, encoding="utf-8", newline="") as f_in,
        open(path, "w", encoding="utf-8", newline="") as f_out,
    ):
        writer = csv.writer(f_out)
        writer.writerow(["text", "response"])
        for row in csv.DictReader(f_in):
            writer.writerow([row["text"], row["response"]])
    return path


def main() -> None:
    load_env()
    from adaption import Adaption, RateLimitError

    if not os.environ.get("ADAPTION_API_KEY"):
        raise SystemExit("ADAPTION_API_KEY not set")
    client = Adaption()
    step = sys.argv[1] if len(sys.argv) > 1 else ""

    if step == "upload":
        uploaded = client.datasets.upload_file(
            str(seed_csv()),
            name="triage-extraction-seed",
            processing_mode="raw",
            column_mapping={"prompt": "text", "completion": "response"},
        )
        dataset_id = uploaded.dataset_id
        for _ in range(60):
            status = client.datasets.get_status(dataset_id)
            if getattr(status, "row_count", None):
                break
            time.sleep(5)
        save(seed_dataset_id=dataset_id)
        print("seed dataset", dataset_id, status)

    elif step in ("estimate", "augment"):
        rows = int(sys.argv[2])
        seed_id = state()["seed_dataset_id"]
        quote = client.datasets.augment(seed_id, similar_rows=rows, estimate=True)
        print(quote)
        if step == "augment":
            guard(
                float(getattr(quote, "estimated_credits_consumed", 0) or 0),
                getattr(quote, "available_credits", None),
            )
            run = client.datasets.augment(
                seed_id, similar_rows=rows, idempotency_key=f"augment-{seed_id}-{rows}"
            )
            new_id = getattr(run, "dataset_id", None) or getattr(run, "id", None)
            save(
                grown_dataset_id=new_id,
                credits_committed=spent_so_far()
                + float(getattr(quote, "estimated_credits_consumed", 0) or 0),
            )
            print("started", new_id)
            status = client.datasets.wait_for_completion(new_id, timeout=3600)
            print(status)

    elif step in ("invent-estimate", "invent"):
        rows = int(sys.argv[2])
        prompt = (
            HERE / os.environ.get("INVENT_PROMPT", "invent_prompt.txt")
        ).read_text(encoding="utf-8")
        tag = os.environ.get("INVENT_TAG", "v1")
        spec = dict(
            name=f"triage-invent-{rows}" + ("" if tag == "v1" else f"-{tag}"),
            training_type="instruction_dataset",
            rows=rows,
            dataset_prompt=prompt,
        )
        quote = client.datasets.invent(estimate=True, **spec)
        print(quote)
        if step == "invent":
            guard(float(quote.estimated_credits or 0), quote.available_credits)
            run = client.datasets.invent(idempotency_key=f"invent-{rows}-{tag}", **spec)
            new_id = getattr(run, "dataset_id", None) or run.id
            save(
                **{
                    "invented_dataset_id"
                    if tag == "v1"
                    else f"invented_{tag}_id": new_id
                },
                credits_committed=spent_so_far() + float(quote.estimated_credits or 0),
            )
            print("started", new_id)
            print(client.datasets.wait_for_completion(new_id, timeout=3600))
            path = RUN / ("invented.jsonl" if tag == "v1" else f"invented_{tag}.jsonl")
            client.datasets.download(new_id, file_format="jsonl").write_to_file(
                str(path)
            )
            print("saved", path)

    elif step == "adapt-upload":
        # Upload in the default "adapt" mode (not raw), one dataset per training type.
        kind = sys.argv[2]  # instruction_dataset | preference_pairs
        uploaded = client.datasets.upload_file(
            str(RUN / "train.csv"), name=f"triage-train-adapt-{kind}"
        )
        dataset_id = uploaded.dataset_id
        for _ in range(120):
            status = client.datasets.get_status(dataset_id)
            print(status)
            if getattr(status, "row_count", None):
                break
            time.sleep(5)
        save(**{f"adapt_{kind}_id": dataset_id})
        print("uploaded", kind, dataset_id)

    elif step in ("adapt-estimate", "adapt"):
        kind = sys.argv[2]
        dataset_id = state()[f"adapt_{kind}_id"]
        spec = dict(
            column_mapping={"prompt": "text", "completion": "response"},
            brand_controls={
                "blueprint": (HERE / "blueprint_rules.txt").read_text(encoding="utf-8"),
                "length": "minimal",
            },
            recipe_specification={"recipes": {"prompt_rephrase": False}},
            training_type=kind,
        )

        def call(**extra):
            # A call can be rate limited (HTTP 429): wait as told, then try again.
            # Only a call that failed is retried, so no run is ever started twice.
            for attempt in range(4):
                try:
                    return client.datasets.adapt(dataset_id, **spec, **extra)
                except RateLimitError as error:
                    found = re.search(r"Retry after (\d+)", str(error))
                    wait = int(found.group(1)) + 10 if found else 600
                    print(f"rate limited; retrying in {wait}s (attempt {attempt + 1})")
                    time.sleep(wait)
            raise SystemExit("still rate limited after 4 attempts")

        quote = call(estimate=True)
        print(quote)
        if step == "adapt":
            cost = float(getattr(quote, "estimated_credits_consumed", 0) or 0)
            guard(cost, getattr(quote, "available_credits", None))
            run = call()
            save(credits_committed=spent_so_far() + cost)
            print("started", run)
            print(client.datasets.wait_for_completion(dataset_id, timeout=7200))
            path = RUN / f"adapted_{kind}.jsonl"
            client.datasets.download(dataset_id, file_format="jsonl").write_to_file(
                str(path)
            )
            print("saved", path)

    elif step == "wait-dataset":
        # Attach to a run that already started (for example after a restart): wait
        # for it and download the result. Starts nothing and spends nothing.
        # usage: wait-dataset <state key> <output file name>
        dataset_id = state()[sys.argv[2]]
        print(client.datasets.wait_for_completion(dataset_id, timeout=7200))
        path = RUN / sys.argv[3]
        client.datasets.download(dataset_id, file_format="jsonl").write_to_file(
            str(path)
        )
        print("saved", path)

    elif step == "credits":
        quote = client.datasets.invent(
            rows=1, estimate=True, dataset_prompt="medical symptoms"
        )
        print("available credits:", quote.available_credits)

    elif step == "upload-train":
        uploaded = client.datasets.upload_file(
            str(RUN / os.environ.get("TRAIN_FILE", "train.csv")),
            name=os.environ.get("TRAIN_NAME", "triage-extraction-train"),
            processing_mode="raw",
            column_mapping={"prompt": "text", "completion": "response"},
        )
        dataset_id = uploaded.dataset_id
        for _ in range(120):
            status = client.datasets.get_status(dataset_id)
            if getattr(status, "row_count", None):
                break
            time.sleep(5)
        save(clean_dataset_id=dataset_id)
        print("train dataset", dataset_id, status)

    elif step == "download":
        dataset_id = state()["grown_dataset_id"]
        path = RUN / "grown.jsonl"
        client.datasets.download(dataset_id, file_format="jsonl").write_to_file(
            str(path)
        )
        print("saved", path)

    elif step == "train":
        dataset_id = state().get("clean_dataset_id") or state()["grown_dataset_id"]
        kwargs = dict(
            dataset_id=dataset_id,
            model=MODEL,
            training_method="instruction",
            column_mapping={"prompt": "text", "completion": "response"},
            augmentation_domain_rows=0,
            augmentation_general_rows=0,
            max_iterations=int(os.environ.get("MAX_ITERATIONS", "2")),
            idempotency_key=(
                f"train-{dataset_id}-{MODEL}-{os.environ.get('ATTEMPT', '1')}"
            ),
        )
        if os.environ.get("TRAIN_EXTRA"):
            kwargs.update(json.loads(os.environ["TRAIN_EXTRA"]))
        run = client.autoscientist.create(**kwargs)
        save(run_id=run.id, model=MODEL)
        print("started run", run.id, run.status)

    elif step == "wait":
        run_id = state()["run_id"]
        run = client.autoscientist.wait_for_completion(run_id)
        print(run)
        save(run_status=str(run.status))
        if str(run.status) == "succeeded":
            target = RUN / "best-checkpoint.tgz"
            with client.autoscientist.with_streaming_response.download(run_id) as r:
                r.stream_to_file(str(target))
            print("weights saved", target)

    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
