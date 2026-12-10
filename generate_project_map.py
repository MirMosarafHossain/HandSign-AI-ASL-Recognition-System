from pathlib import Path
import ast

root = Path(__file__).resolve().parent
output = root / "PROJECT_ANALYSIS_REPORT.md"

excluded = {".venv", "__pycache__", ".git", "node_modules"}

files = [
    p for p in root.rglob("*")
    if p.is_file()
    and not any(part in excluded for part in p.parts)
    and p.name != "generate_project_map.py"
]

report = []
report.append("# HandSign AI – ASL Recognition System")
report.append("\n## Project Location")
report.append(str(root))

report.append("\n## Project Files")
for p in sorted(files):
    report.append("- " + str(p.relative_to(root)))

report.append("\n## Python File Analysis")

for p in files:
    if p.suffix.lower() != ".py":
        continue

    report.append("\n### " + str(p.relative_to(root)))

    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="ignore"))
        imports = set()
        functions = set()
        classes = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(x.name for x in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add(node.module or "")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.add(node.name)
            elif isinstance(node, ast.ClassDef):
                classes.add(node.name)

        report.append("Imports: " + ", ".join(sorted(imports)))
        report.append("Functions: " + ", ".join(sorted(functions)))
        report.append("Classes: " + ", ".join(sorted(classes)))

    except Exception as error:
        report.append("Error: " + str(error))

report.append("\n## Saved Models")

model_extensions = {".keras", ".h5", ".pkl", ".joblib", ".tflite"}
models = [p for p in files if p.suffix.lower() in model_extensions]

for p in models:
    size = p.stat().st_size / (1024 * 1024)
    report.append(f"- {p.relative_to(root)} ({size:.2f} MB)")

if not models:
    report.append("No model files found.")

report.append("\n## Image Dataset")

dataset = root / "data" / "asl_image_dataset"

if dataset.exists():
    total = 0

    for folder in sorted(dataset.iterdir()):
        if folder.is_dir():
            count = sum(
                1 for image in folder.iterdir()
                if image.is_file()
                and image.suffix.lower() in
                {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            )
            total += count
            report.append(f"- {folder.name}: {count} images")

    report.append(f"\nTotal images: {total}")
else:
    report.append("Dataset folder not found.")

report.append("\n## Proposed Architecture")
report.append("Camera -> OpenCV -> MediaPipe Hand Detection")
report.append("-> Hand Landmarks -> Static / Motion Recognition")
report.append("-> English Text -> Sentence Formation -> Optional TTS")
report.append("\nNote: This is a proposed overview, not proof of full integration.")

report.append("\n## Summary")
report.append(f"Total files scanned: {len(files)}")

output.write_text("\n".join(report), encoding="utf-8")

print("Project analysis completed successfully!")
print("Files scanned:", len(files))
print("Report saved to:", output)