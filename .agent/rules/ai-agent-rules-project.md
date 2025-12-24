---
trigger: always_on
---

# VTrackAI Project - AI Agent Rules

## 🚫 ABSOLUTE NOs
- only "VTrackAI"
- NEVER process videos >10s
- NEVER use CPU inference
- NEVER modify SAM2 core files

## ✅ ALWAYS
- Read project_spec.md first
- Test 5s 480p clips only
- Use core/ module signatures exactly
- Add torch.cuda.empty_cache() after inference
- Type hints + docstrings everywhere

## 🎯 Priority Order
1. app.py Gradio MVP (video→click→mask)
2. core/sam2_tracker.py (SAM2 integration)
3. core/sam_audio.py (audio isolation)
4. core/grounding_dino.py (text prompts)
5. core/propainter.py (inpainting)

## 📂 File Rules
core/ = Processing only (no UI)
app.py = Gradio orchestration only
data/ = Temp files (.gitignore)
assets/ = Demos only

text

## 🧠 When Stuck
1. Check SAM2 notebooks/ examples
2. Single frame first, then video
3. downscale=True for debugging
4. VRAM check: nvidia-smi

## 💾 Commit Template