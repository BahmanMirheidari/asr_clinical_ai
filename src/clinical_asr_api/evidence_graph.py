import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field


class EvidenceFinding(BaseModel):
    target: str = Field(description="Candidate output this observation relates to")
    transcript_quote: str = Field(description="Exact quote from the supplied transcript")
    observation: str = Field(description="Observable language feature, without diagnosis")
    interpretation: str = Field(description="Cautious relevance to the candidate output")
    source_ids: list[str] = Field(description="IDs of retrieved sources supporting context")


class EvidenceReport(BaseModel):
    findings: list[EvidenceFinding]
    limitations: list[str]


class AgenticFinding(BaseModel):
    target: str
    transcript_quote: str
    rationale: str
    source_ids: list[str]


class AgenticPrediction(BaseModel):
    diagnosis_label: Literal["HC", "MCI", "dementia"] | None = None
    phq9_total: float | None = None
    gad7_total: float | None = None
    moca_total: float | None = None
    moca_subscores: dict[str, float] = Field(default_factory=dict)
    rationale_findings: list[AgenticFinding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class EvidenceState(TypedDict, total=False):
    transcript: str
    predictions: dict[str, Any]
    requested_target: str
    documents: list[Document]
    report: dict[str, Any]
    agentic_prediction: dict[str, Any]


SUPPORTED_SUFFIXES = {".csv", ".json", ".md", ".txt"}


def _read_documents(source_dir: str | Path) -> list[Document]:
    root = Path(source_dir)
    if not root.is_dir():
        raise ValueError(f"Knowledge directory does not exist: {root}")

    documents = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        relative_path = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as file:
                for row_number, row in enumerate(csv.DictReader(file), start=2):
                    documents.append(
                        Document(
                            page_content=json.dumps(row, ensure_ascii=True, sort_keys=True),
                            metadata={"source": relative_path, "row": row_number},
                        )
                    )
        elif path.suffix.lower() == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            entries = data if isinstance(data, list) else [data]
            for entry_number, entry in enumerate(entries, start=1):
                documents.append(
                    Document(
                        page_content=json.dumps(entry, ensure_ascii=True, sort_keys=True),
                        metadata={"source": relative_path, "entry": entry_number},
                    )
                )
        else:
            content = path.read_text(encoding="utf-8").strip()
            if content:
                documents.append(
                    Document(page_content=content, metadata={"source": relative_path})
                )
    if not documents:
        raise ValueError(
            f"No supported, nonempty source files found in {root}. Add at least "
            "one nonempty .csv, .json, .md, or .txt file, or use --source-dir examples "
            "to index the bundled synthetic demo data."
        )
    return documents


def _embeddings(base_url: str, embedding_model: str) -> OllamaEmbeddings:
    return OllamaEmbeddings(model=embedding_model, base_url=base_url)


def index_knowledge(
    source_dir: str | Path,
    index_dir: str | Path,
) -> int:
    documents = _read_documents(source_dir)
    destination = Path(index_dir)
    destination.mkdir(parents=True, exist_ok=True)
    index_file = destination / "documents.json"
    payload = [
        {"page_content": item.page_content, "metadata": item.metadata}
        for item in documents
    ]
    index_file.write_text(
        json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
    )
    return len(documents)


def create_evidence_graph(
    index_dir: str | Path | None,
    model: str,
    base_url: str,
    embedding_model: str,
    retrieval_k: int = 5,
    documents: list[Document] | None = None,
    run_evidence_analysis: bool = True,
):
    if documents is None:
        if index_dir is None:
            raise ValueError("Provide either index_dir or fold-specific documents")
        index_file = Path(index_dir) / "documents.json"
        if not index_file.is_file():
            raise ValueError(
                f"RAG index not found at {index_dir}; run the evidence index command first"
            )
        documents = [
            Document(**item)
            for item in json.loads(index_file.read_text(encoding="utf-8"))
        ]
    if not documents:
        raise ValueError("RAG evidence contains no documents")
    store = InMemoryVectorStore.from_documents(
        documents, embedding=_embeddings(base_url, embedding_model)
    )
    retriever = store.as_retriever(search_kwargs={"k": retrieval_k})
    structured_llm = (
        ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0,
            format="json",
        ).with_structured_output(EvidenceReport)
        if run_evidence_analysis
        else None
    )
    agentic_llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        format="json",
    ).with_structured_output(AgenticPrediction)

    def retrieve(state: EvidenceState) -> dict[str, Any]:
        return {"documents": retriever.invoke(state["transcript"])}

    def analyze(state: EvidenceState) -> dict[str, Any]:
        documents = state.get("documents", [])
        source_map = {
            f"S{index}": document
            for index, document in enumerate(documents, start=1)
        }
        context = "\n\n".join(
            f"[{source_id}] {document.metadata.get('source', 'unknown')}: "
            f"{document.page_content}"
            for source_id, document in source_map.items()
        )
        allowed_ids = set(source_map)
        report = None
        if structured_llm is not None:
            prompt = [
                SystemMessage(
                    content=(
                        "You are a research evidence extraction assistant. Do not diagnose, "
                        "assign or change labels, calculate scores, or claim that a transcript "
                        "proves a condition. The supplied candidate outputs come from a "
                        "separate supervised model and must remain unchanged. Extract only "
                        "observable language clues that are exact quotes from the transcript. "
                        "Use retrieved sources as context, not as proof about this person. "
                        "Every source_ids value must be one of the supplied IDs. If evidence "
                        "is weak or absent, return no finding and state that limitation."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Transcript:\n{state['transcript']}\n\n"
                        "Candidate outputs (do not change):\n"
                        f"{json.dumps(state.get('predictions', {}), ensure_ascii=True, sort_keys=True)}\n\n"
                        f"Retrieved sources:\n{context}\n\n"
                        "Return cautious, quote-grounded observations and source IDs. "
                        "Do not infer mood, anxiety, cognition, or diagnosis from a task "
                        "response unless the transcript itself directly supports the wording."
                    )
                ),
            ]
            report = structured_llm.invoke(prompt)
            report.findings = [
                finding
                for finding in report.findings
                if finding.transcript_quote
                and finding.transcript_quote in state["transcript"]
            ]
            for finding in report.findings:
                finding.source_ids = [
                    source_id for source_id in finding.source_ids if source_id in allowed_ids
                ]
        requested_target = state.get("requested_target", "all targets")
        agentic_prompt = [
            SystemMessage(
                content=(
                    "You are a local research assistant producing an independent, "
                    "unvalidated hypothesis from transcript text and retrieved "
                    "de-identified human-reviewed examples or protocol sources. Do not "
                    "see or reproduce any classical model prediction. The requested "
                    f"target is {requested_target}; return null for all other output "
                    "fields. Propose only the requested diagnosis category "
                    "(HC, MCI, dementia) or scale score "
                    "when the text and retrieved context provide a defensible basis; "
                    "otherwise leave the field null and explain uncertainty. Do not "
                    "claim that language proves a diagnosis. Do not infer low mood or "
                    "anxiety from task performance alone; report only direct transcript "
                    "evidence. Every rationale quote must be an exact substring of the "
                    "transcript and every source ID must be supplied. Predictions and "
                    "rationales are not clinical advice, calibrated probabilities, or "
                    "validated measurements."
                )
            ),
            HumanMessage(
                content=(
                    f"Transcript:\n{state['transcript']}\n\n"
                    f"Retrieved approved context and examples:\n{context}\n\n"
                    f"Return an independent proposal for {requested_target} only. "
                    "Expected scale ranges are "
                    "PHQ-9 0-27, GAD-7 0-21, and MoCA total 0-30. Include only "
                    "evidence-supported MoCA subscores and cite sources using their IDs."
                )
            ),
        ]
        agentic = agentic_llm.invoke(agentic_prompt)
        agentic.limitations = list(agentic.limitations)
        limits = {"phq9_total": (0.0, 27.0), "gad7_total": (0.0, 21.0), "moca_total": (0.0, 30.0)}
        for field_name, (minimum, maximum) in limits.items():
            value = getattr(agentic, field_name)
            if value is not None and not minimum <= value <= maximum:
                setattr(agentic, field_name, None)
                agentic.limitations.append(
                    f"The proposed {field_name} was outside its allowed scale range and was omitted."
                )
        subscore_maxima = {
            "visuospatial_executive": 5,
            "naming": 3,
            "attention": 6,
            "language": 3,
            "abstraction": 2,
            "delayed_recall": 5,
            "orientation": 6,
        }
        valid_subscores = {}
        for key, value in agentic.moca_subscores.items():
            normalized_key = key.strip().lower().replace(" ", "_").replace("/", "_")
            normalized_key = "_".join(part for part in normalized_key.split("_") if part)
            maximum = subscore_maxima.get(normalized_key)
            if maximum is not None and 0 <= value <= maximum:
                valid_subscores[normalized_key] = value
            else:
                agentic.limitations.append(
                    f"MoCA subscore {key!r} was unknown or outside its allowed range and was omitted."
                )
        agentic.moca_subscores = valid_subscores
        agentic.rationale_findings = [
            finding
            for finding in agentic.rationale_findings
            if finding.transcript_quote
            and finding.transcript_quote in state["transcript"]
        ]
        for finding in agentic.rationale_findings:
            finding.source_ids = [
                source_id for source_id in finding.source_ids if source_id in allowed_ids
            ]
        retrieved_sources = [
            {
                "source_id": source_id,
                "source": document.metadata.get("source", "unknown"),
                "excerpt": document.page_content[:1000],
            }
            for source_id, document in source_map.items()
        ]
        return {
            "report": (
                {
                    **report.model_dump(),
                    "retrieved_sources": retrieved_sources,
                }
                if report is not None
                else None
            ),
            "agentic_prediction": {
                **agentic.model_dump(),
                "model_backend": "llama_rag_agentic",
                "proposals_are_calibrated": False,
                "validated_by_human": False,
                "retrieved_sources": retrieved_sources,
            },
        }

    builder = StateGraph(EvidenceState)
    builder.add_node("retrieve", retrieve)
    builder.add_node("analyze", analyze)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "analyze")
    builder.add_edge("analyze", END)
    return builder.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Index local RAG evidence sources")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path(os.getenv("CLINICAL_ASR_RAG_INDEX", "data/rag_index")),
    )
    args = parser.parse_args()
    try:
        count = index_knowledge(args.source_dir, args.index_dir)
    except ValueError as error:
        parser.error(str(error))
    print(f"Indexed {count} evidence documents into {args.index_dir}")


if __name__ == "__main__":
    main()