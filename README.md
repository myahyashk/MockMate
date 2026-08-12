# 🎯 MockMate — AI Interview Coach & Performance Evaluator

> An intelligent technical and behavioral interview coaching agent engineered for the Central AI Developer Internship, leveraging Python, FastAPI, and Google Gemini to provide real-time evaluation, scoring, and constructive feedback.

## 🚀 Overview
MockMate bridges the gap for job seekers practicing in isolation by simulating realistic interviews and delivering objective, multi-dimensional feedback. Built as part of the **Central AI Developer Internship** certification, it ingests candidate responses against target role contexts, evaluates performance, highlights core strengths and weaknesses, and automatically generates polished, professional answer rewrites.

## 🛠️ Tech Stack & Architecture
- **Framework:** FastAPI, Uvicorn
- **AI Integration:** Google GenAI SDK (`google-genai`), Google Gemini 1.5 Flash
- **Data Validation:** Pydantic (Strict schema modeling & validation)
- **Deployment & Ops:** Environment-based security management, Central AI marketplace runtime

## 🔌 Core API Schema
The agent processes candidate interview inputs via its backend workflow and returns a validated JSON structure containing:
- **`performanceScore`**: Quantitative multi-dimensional scoring against target interview roles.
- **`strengthsAndWeaknesses`**: Detailed breakdown of what the candidate did well and areas requiring refinement.
- **`constructiveFeedback`**: Actionable insights on structure, clarity, and technical depth.
- **`modelRewrites`**: Polished, professional answer rewrites to elevate the candidate's response quality.

## 🏆 Certification
Built and submitted as part of the **Central AI Certified Developer Internship** (Credential ID: `CAI-2026-000005`).