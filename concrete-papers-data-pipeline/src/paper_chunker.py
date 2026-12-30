"""Downloads open-access papers from Semantic Scholar, converts PDFs to Markdown with Docling, and splits the methodology
and results/discussion sections into  chunks written as JSONL."""

import html
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import requests
import tiktoken

from dotenv import load_dotenv
from requests.exceptions import ConnectionError, HTTPError, SSLError, Timeout
from semanticscholar import SemanticScholar

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions


# Schematic scholar api key
load_dotenv()
S2_API_KEY = os.getenv("S2_API_KEY")
if not S2_API_KEY:
    raise RuntimeError("S2_API_KEY not found in environment / .env")


def any_term_matches(text, terms):
    """Whole-word/phrase match, case-insensitive, no substring false-positives."""
    for term in terms:
        pattern = rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])"
        if re.search(pattern, text):
            return True
    return False


def is_relevant_paper(title, abstract):
    """Checks if paper is relevant for download."""

    full_text = (title.lower()) + " " + ((abstract or "").lower())

    soil_related_terms = [
        "soil",
        "laterite",
        "road",
        "pavement",
        "asphalt",
        "bitumen",
        "geotechnical",
    ]

    if any_term_matches(title.lower(), soil_related_terms):
        return False

    policy_terms = [
        "delphi",
        "questionnaire",
        "expert survey",
        "likert scale",
        "semi-structured interview",
        "focus group",
        "policy",
        "sustainability assessment",
        "life cycle assessment",
        "review",
        "literature review",
        "state of the art",
        "meta-analysis",
    ]
    if any_term_matches(full_text, policy_terms):
        return False

    if any_term_matches(full_text, ["asphalt", "asphaltic", "bitumen", "bituminous"]):
        return False

    experimental_keywords = [
        "compressive strength",
        "tensile strength",
        "flexural strength",
        "mechanical properties",
        "mix design",
        "mix proportion",
        "mix ratio",
        "workability",
        "slump",
        "water-cement",
        "curing",
        "durability",
        "microstructure",
        "sem",
        "xrd",
        "tga",
        "specimen",
        "testing",
        "experimental",
        "trial mix",
        "sample preparation",
        "test results",
        "replacement",
        "replace",
        "substitution",
        "substituted",
        "supplementary cementitious",
        "cement replacement",
        "aggregate replacement",
        "alternative material",
    ]
    if not any_term_matches(full_text, experimental_keywords):
        return False

    core_subject_terms = [
        "concrete",
        "mortar",
        "cement paste",
        "cement",
        "cementitious",
        "cementitious material",
        "geopolymer",
        "alkali-activated",
        "alkali activated",
    ]
    if not any_term_matches(full_text, core_subject_terms):
        return False

    return True


def create_file_name(result):
    """Create pdf filename."""
    paper_id = result["paperId"]
    title = result["title"]
    year = result["year"]
    title_mod = re.sub(r"[^A-Za-z0-9_-]", "_", "_".join(title.split()[:8]))[:90]
    return f"{paper_id[:5]}_{title_mod}_{year}"


def download_s2_papers(
    api_key, materials_list, paper_count_per_material, save_dir, metadata_path
):
    """Downloads papers from Semantic Scholar to disk."""
    metadata = []
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as saved:
            metadata = [json.loads(line) for line in saved if line.strip()]

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/pdf,text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5",
        "Connection": "keep-alive",
    }

    sch = SemanticScholar(api_key=api_key)
    paper_ids = {
        item["paper_id"]
        for item in metadata
        if (save_dir / (item["file_name"] + ".pdf")).exists()
    }

    # open metadata file in append mode once, write as we go
    with open(metadata_path, "a", encoding="utf-8") as metadata_file:
        for material in materials_list:
            search_query = f'"{material}" concrete'

            # retry/guard the initial search_paper call ---
            results = None
            for attempt in range(5):
                try:
                    results = sch.search_paper(
                        query=search_query,
                        publication_types=["JournalArticle"],
                        open_access_pdf=True,
                        year="2020-",
                    )
                    break
                except Exception as e:
                    wait = 5 * (attempt + 1)
                    print(
                        f"search_paper failed for '{search_query}' "
                        f"(attempt {attempt + 1}/5): {e} — retrying in {wait}s"
                    )
                    time.sleep(wait)

            if results is None:
                print(f"Skipping material '{material}' — search_paper kept failing")
                continue

            saved_downloads_count = 0
            result_iter = iter(results)
            pagination_retries = 0

            while True:
                try:
                    result = next(result_iter)
                except StopIteration:
                    break
                except Exception as e:
                    pagination_retries += 1
                    if pagination_retries > 5:
                        print(
                            f"Giving up pagination for '{search_query}' after repeated errors: {e}"
                        )
                        break
                    print(
                        f" API error mid-pagination for '{search_query}': {e} — retrying in 5s"
                    )
                    time.sleep(5)
                    continue

                try:
                    paper_id = result["paperId"]
                    paper_title = result["title"]
                    oa = result["openAccessPdf"]

                    if not oa:
                        continue

                    pdf_url = oa["url"]
                    license = oa["license"]
                except Exception:
                    continue

                if paper_id not in paper_ids:
                    if license == "CCBY" and is_relevant_paper(
                        result["title"], result["abstract"]
                    ):
                        file_name = create_file_name(result)
                        pdf_path = save_dir / f"{file_name}.pdf"

                        if not pdf_url or not pdf_url.startswith("https://"):
                            continue

                        try:
                            response = requests.get(
                                pdf_url, headers=headers, timeout=60
                            )
                            response.raise_for_status()
                        except (SSLError, ConnectionError, HTTPError, Timeout) as e:
                            print(f"Skip {file_name}: {e}")
                            continue

                        try:
                            content_type = response.headers.get(
                                "content-type", ""
                            ).lower()
                            if "pdf" in content_type or response.content[:4] == b"%PDF":
                                with open(pdf_path, "wb") as f:
                                    f.write(response.content)
                                print(f"{file_name}: saved to disk")

                                saved_downloads_count += 1
                                paper_ids.add(paper_id)

                                record = {
                                    "paper_id": paper_id,
                                    "license": license,
                                    "source_pdf": pdf_url,
                                    "doi": (result["externalIds"] or {}).get("DOI"),
                                    "title": paper_title,
                                    "authors": [a["name"] for a in result["authors"]],
                                    "year": result["year"],
                                    "venue": result["venue"],
                                    "journalName": (result["journal"] or {}).get(
                                        "name"
                                    ),
                                    "publicationDate": result["publicationDate"],
                                    "isOpenAccess": result["isOpenAccess"],
                                    "url": result["url"],
                                    "citationCount": result["citationCount"],
                                    "abstract": result["abstract"],
                                    "retrieved_for": material,
                                    "time_downloaded": datetime.now().strftime(
                                        "%B %d, %Y at %I:%M %p"
                                    ),
                                    "file_name": file_name,
                                }
                                metadata.append(record)

                                # --- FIX 2: write metadata immediately, don't wait till the end ---
                                metadata_file.write(
                                    json.dumps(record, ensure_ascii=False) + "\n"
                                )
                                metadata_file.flush()
                            else:
                                print(f"Skip {file_name}: not a PDF")
                        except Exception as e:
                            print(f"Skip {file_name}: unexpected error - {e}")
                            continue

                if saved_downloads_count == paper_count_per_material:
                    break

            time.sleep(2)

    return metadata


def docling_paper_converter():
    """Create and return a Docling converter instance."""
    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_table_structure = True
    pipeline_options.do_ocr = False
    pipeline_options.generate_page_images = False
    pipeline_options.generate_picture_images = False

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    return converter


def convert_paper_to_markdown(converter, paper_path):
    """Convert a PDF to Markdown using Docling."""
    result = converter.convert(paper_path)
    return result.document.export_to_markdown()


def clean_markdown(text):
    """Clean Docling extracted Markdown."""
    text = re.sub(r"<!-- image -->", "", text)
    text = re.sub(r"<!-- formula-not-decoded -->", "", text)
    text = re.sub(r"\n\s*\n", "\n\n", text)
    text = text.strip()
    text = re.sub(r" +", " ", text)
    text = html.unescape(text)
    return text


def get_headers(text):
    """
    Find all Markdown headers in the text.
    Returns a list of (title, position, level).
    """
    pattern = r"^(#{1,6})\s+(.+?)$"
    headers = []

    for match in re.finditer(pattern, text, re.MULTILINE):
        level = len(match.group(1))
        title = match.group(2).strip()
        position = match.start()
        headers.append((title, position, level))

    return headers


def find_sections(headers, section):
    """Find sections using Conclusion as the anchor."""
    section = section.lower()

    SECTION_PATTERNS = {
        "methodology": [
            "method",
            "methodology",
            "materials and methods",
            "materials & methods",
            "experimental program",
            "experimental procedure",
            "materials",
        ],
        "results_discussion": [
            "results",
            "discussion",
            "result and discussion",
            "results and discussion",
            "results & discussion",
            "results and analysis",
            "results & analysis",
        ],
    }

    if section == "conclusion":
        for text, pos, level in headers:
            if "conclusion" in text.lower():
                return text, pos, level
        return None

    concl_pos = None
    for idx, (text, pos, level) in enumerate(headers):
        if "conclusion" in text.lower():
            concl_pos = idx
            break

    if concl_pos is not None:
        search_headers = headers[:concl_pos]
    else:
        search_headers = headers

    if section == "methodology":
        patterns = SECTION_PATTERNS["methodology"]
    elif section == "results_discussion":
        patterns = SECTION_PATTERNS["results_discussion"]
    else:
        return None

    for text, pos, level in reversed(search_headers):
        text_lower = text.lower()
        for keyword in patterns:
            if keyword in text_lower:
                return text, pos, level

    return None


def find_references(headers):
    """Find the first References header position."""
    ref_keywords = ["references", "bibliography", "works cited", "literature cited"]
    for text, pos, level in headers:
        text_lower = text.lower()
        for keyword in ref_keywords:
            if keyword in text_lower:
                return pos
    return None


def align_to_paragraph(text, start_pos, end_pos=None):
    """Align start and end positions to paragraph boundaries."""
    if start_pos <= 0:  # Align Start
        aligned_start = 0
    else:
        search_start = max(0, start_pos - 5000)
        last_break = text.rfind("\n\n", search_start, start_pos)

        if last_break != -1:
            aligned_start = last_break + 2
        else:
            last_break = text.rfind("\n", search_start, start_pos)
            if last_break != -1:
                aligned_start = last_break + 1
            else:
                aligned_start = 0

    # Align End
    if end_pos is None or end_pos >= len(text):
        aligned_end = len(text)
    else:
        next_break = text.find("\n\n", end_pos)

        if next_break != -1:
            aligned_end = next_break
        else:
            next_break = text.find("\n", end_pos)
            if next_break != -1:
                aligned_end = next_break
            else:
                aligned_end = len(text)

    return aligned_start, aligned_end


def extract_fallback(md_text, headers, conclusion_pos, references_pos=None):
    """
    Fallback for extraction:
    - If conclusion exists: take from halfway through headers before Conclusion.
    - If conclusion doesn't exist: take ~15,000 chars from middle of paper.
    Always aligns to paragraph boundaries and stops before references.
    """

    # Helper to get safe end (never pass references)
    def safe_end(end):
        if references_pos is not None:
            return min(references_pos, end)
        return end

    if not conclusion_pos:
        mid = len(md_text) // 2
        end = min(mid + 15000, len(md_text))
        end = safe_end(end)  # ensure we don't cross references
        start, end = align_to_paragraph(md_text, mid, end)
        return md_text[start:end]

    conclusion_position = conclusion_pos

    headers_before = []
    for title, pos, level in headers:
        if pos < conclusion_position:
            headers_before.append((title, pos, level))
        else:
            break

    num_headers = len(headers_before)

    if num_headers == 0:
        start = max(0, conclusion_position - 10000)
        start, end = align_to_paragraph(md_text, start, conclusion_position)
        # ensure the end doesn't cross references
        end = safe_end(end)
        return md_text[start:end]

    half_index = num_headers // 2
    start_pos = headers_before[half_index][1]

    start, end = align_to_paragraph(md_text, start_pos, conclusion_position)
    # ensure the end doesn't cross references
    end = safe_end(end)
    return md_text[start:end]


def extract_section(md_text, headers, section_to_extract):
    """
    Extract a specific section from the Markdown text.
    Returns the section text, or None if not found.
    """
    methodology_result = find_sections(headers, "methodology")
    results_discussion_result = find_sections(headers, "results_discussion")
    conclusion_result = find_sections(headers, "conclusion")

    references_pos = find_references(headers)

    methodology_pos = methodology_result[1] if methodology_result else None
    results_discussion_pos = (
        results_discussion_result[1] if results_discussion_result else None
    )
    conclusion_pos = conclusion_result[1] if conclusion_result else None

    # Helper to get the end boundary (stop before references if they exist)
    def get_end_boundary(default_end):
        if references_pos is not None:
            return min(references_pos, default_end)
        return default_end

    if section_to_extract == "methodology" and methodology_pos is not None:
        if results_discussion_pos is not None:
            end_pos = results_discussion_pos
        elif conclusion_pos is not None:
            end_pos = conclusion_pos
        else:
            end_pos = get_end_boundary(len(md_text))
        return md_text[methodology_pos:end_pos]

    elif (
        section_to_extract == "results_discussion"
        and results_discussion_pos is not None
    ):
        if conclusion_pos is not None:
            end_pos = conclusion_pos
        else:
            end_pos = get_end_boundary(len(md_text))
        return md_text[results_discussion_pos:end_pos]

    elif section_to_extract == "conclusion" and conclusion_pos is not None:
        # Stop before references if they appear after the conclusion
        if references_pos is not None and references_pos > conclusion_pos:
            return md_text[conclusion_pos:references_pos]
        return md_text[conclusion_pos:]

    elif section_to_extract in ["methodology", "results_discussion", "conclusion"]:
        # Fallback: ensure the fallback doesn't include references
        return extract_fallback(md_text, headers, conclusion_pos, references_pos)

    else:
        return None


def count_tokens(paragraph, tokenizer):
    """Count tokens in a paragraph using tokenizer."""
    return len(tokenizer.encode(paragraph))


def chunk_papers(md_text, tokenizer, section, max_tokens=450):
    """
    Chunk paper Markdown by paragraphs.
    Keeps chunks within 450 tokens except for individually oversized paragraphs.
    """
    paper_headers = get_headers(md_text)
    extracted_section = extract_section(md_text, paper_headers, section)

    if not extracted_section:
        return []

    from paragraphs import pack_paragraphs

    return pack_paragraphs(extracted_section, tokenizer, max_tokens)


def get_chunk_metadata(
    chunk_text, chunk_idx, section_name, metadata_lookup, file_name, tokenizer
):
    """Get metadata for a single chunk."""
    chunk_meta = metadata_lookup.get(file_name)
    if not chunk_meta:
        return None

    token_count = len(tokenizer.encode(chunk_text))

    return {
        "chunk_id": f"chunk_{chunk_idx:03}",
        "text": chunk_text,
        "token_count": token_count,
        "section": section_name,
        "paper_id": chunk_meta["paper_id"],
        "paper_title": chunk_meta["title"],
        "paper_year": chunk_meta["year"],
        "paper_url": chunk_meta["url"],
        "downloaded_paper_name": chunk_meta["file_name"],
    }


def process_paper_pipeline(
    api_key,
    materials_list,
    paper_count_per_material,
    downloaded_paper_dir,
    metadata_path,
    tokenizer,
    chunk_path,
):
    """Main pipeline: download papers, extract, chunk, and save."""
    # Download papers & get metadata
    metadata = download_s2_papers(
        api_key=api_key,
        materials_list=materials_list,
        paper_count_per_material=paper_count_per_material,
        save_dir=downloaded_paper_dir,
        metadata_path=metadata_path,
    )

    # metadata lookup once
    metadata_lookup = {meta["file_name"]: meta for meta in metadata}

    downloaded_paper_list = sorted(downloaded_paper_dir.glob("*.pdf"))

    # Docling converter (created once)
    converter = docling_paper_converter()

    temporary = chunk_path.with_suffix(".tmp")
    temporary.write_text("", encoding="utf-8")
    for downloaded_paper in downloaded_paper_list:
        downloaded_paper_file_name = downloaded_paper.stem

        try:
            # Docling extraction
            md_text = convert_paper_to_markdown(converter, downloaded_paper)
            md_text_clean = clean_markdown(md_text)

            section_names = ["methodology", "results_discussion"]

            for section_name in section_names:
                paper_chunks = chunk_papers(
                    md_text_clean, tokenizer, section=section_name, max_tokens=450
                )

                # Write each chunk immediately (append mode)
                with open(temporary, "a", encoding="utf-8") as f:
                    for idx, chunk_text in enumerate(paper_chunks):
                        chunk_metadata = get_chunk_metadata(
                            chunk_text,
                            idx + 1,
                            section_name,
                            metadata_lookup,
                            downloaded_paper_file_name,
                            tokenizer,
                        )
                        if chunk_metadata:
                            f.write(
                                json.dumps(chunk_metadata, ensure_ascii=False) + "\n"
                            )

        except Exception as e:
            print(f"Skip {downloaded_paper.name}: {e}")
            continue

    if not temporary.stat().st_size:
        raise RuntimeError("No chunks extracted. Existing output retained.")
    temporary.replace(chunk_path)
    # Count total number of processed chunks
    with open(chunk_path, "r", encoding="utf-8") as f:
        saved_chunks_total = f.readlines()

    print(f" Downloaded: {len(downloaded_paper_list)} papers")
    print(f" Metadata saved to: {metadata_path}")
    print(f" Total chunks saved: {len(saved_chunks_total)}")
    print(f" Chunks saved to: {chunk_path}")


# RUN PIPELINE
if __name__ == "__main__":
    # Create necessary file paths
    DATA_DIR = Path(__file__).resolve().parents[1] / "data"
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    PAPER_DIR = DATA_DIR / "papers"
    PAPER_DIR.mkdir(parents=True, exist_ok=True)

    METADATA_PATH = DATA_DIR / "downloaded_paper_metadata.jsonl"
    CHUNK_PATH = DATA_DIR / "chunks.jsonl"

    # Materials list
    MATERIALS = [
        # Industrial by-products
        (
            "fly ash",
            "ground granulated blast furnace slag",
            "silica fume",
            "steel slag",
            "copper slag",
            "metakaolin",
            "calcined clay",
            "volcanic ash",
            "glass powder",
        ),
        # Agricultural waste ashes
        (
            "rice husk ash",
            "rice straw ash",
            "palm oil fuel ash",
            "oil palm fibre ash",
            "sugarcane bagasse ash",
            "coconut shell ash",
            "palm kernel shell ash",
            "cassava peel ash",
            "corn cob ash",
            "corn stalk ash",
            "groundnut shell ash",
            "bamboo leaf ash",
            "bamboo ash",
            "sawdust ash",
            "wood ash",
            "eggshell powder",
            "plantain peel ash",
            "banana leaf ash",
            "bean pod ash",
            "cocoa pod ash",
            "cocoa shell ash",
            "cotton stalk ash",
            "wheat straw ash",
        ),
        # Alternative / waste aggregates
        (
            "palm kernel shell",
            "coconut shell",
            "recycled concrete aggregate",
            "recycled brick aggregate",
            "recycled ceramic aggregate",
            "recycled glass aggregate",
            "waste tyre aggregate",
            "rubber aggregate",
            "recycled plastic aggregate",
        ),
        # Alternative natural / waste fibres
        (
            "coconut fibre",
            "coir fibre",
            "palm fibre",
            "sisal fibre",
            "jute fibre",
            "hemp fibre",
            "kenaf fibre",
            "bamboo fibre",
            "sugarcane bagasse fibre",
            "waste textile fibre",
        ),
        # Other recycled / waste-derived materials
        (
            "ceramic waste powder",
            "waste ceramic powder",
            "marble dust",
            "granite powder",
            "quarry dust",
            "red mud",
            "paper sludge ash",
            "waste paper ash",
        ),
    ]

    MATERIALS_FLAT = [item for group in MATERIALS for item in group]

    # Tokenizer
    GPT_TOKENIZER = tiktoken.get_encoding("o200k_base")

    process_paper_pipeline(
        api_key=S2_API_KEY,
        materials_list=MATERIALS_FLAT,
        paper_count_per_material=5,
        downloaded_paper_dir=PAPER_DIR,
        metadata_path=METADATA_PATH,
        tokenizer=GPT_TOKENIZER,
        chunk_path=CHUNK_PATH,
    )
