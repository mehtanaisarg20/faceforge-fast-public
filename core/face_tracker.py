from __future__ import annotations

import os

_BASE = os.environ.get("FACEFORGE_BASE", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
_MODELS = os.environ.get("FACEFORGE_MODELS_DIR", f"{_BASE}/models").replace("\\", "/")
_DATA = os.environ.get("FACEFORGE_DATA_DIR", _BASE).replace("\\", "/")
os.environ["INSIGHTFACE_ROOT"] = f"{_MODELS}/insightface"
os.environ["HF_HOME"] = f"{_DATA}/.cache/huggingface"
os.environ["TORCH_HOME"] = f"{_DATA}/.cache/torch"

from typing import Any

import numpy as np

from core.face_analyzer import FaceAnalyzer
from core.swap_assignment import SwapAssignment


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class FaceTracker:
    def __init__(self, assignments: list[SwapAssignment]):
        self.assignments = assignments
        self.active = [assignment for assignment in assignments if assignment.action != "skip"]
        self.last_similarity_scores: dict[int, float] = {}
        self.last_assignment_by_face: dict[int, SwapAssignment] = {}

    def match_frame(
        self,
        frame_bgr: np.ndarray,
        analyzer: FaceAnalyzer,
    ) -> list[tuple[Any, SwapAssignment | None]]:
        detected_faces = analyzer.get_faces(frame_bgr)
        self.last_similarity_scores = {}
        self.last_assignment_by_face = {}
        if not detected_faces or not self.active:
            return [(face, None) for face in detected_faces]

        similarity_matrix = self.build_similarity_matrix(detected_faces, self.active)
        matches = self.greedy_match(similarity_matrix)
        results: list[tuple[Any, SwapAssignment | None]] = []
        for face_index, face in enumerate(detected_faces):
            assignment = None
            if face_index in matches:
                assignment = self.active[matches[face_index]]
                self.last_similarity_scores[face_index] = float(similarity_matrix[face_index, matches[face_index]])
                self.last_assignment_by_face[face_index] = assignment
            results.append((face, assignment))
        return results

    def build_similarity_matrix(
        self,
        detected_faces: list[Any],
        assignments: list[SwapAssignment],
    ) -> np.ndarray:
        if not detected_faces or not assignments:
            return np.zeros((len(detected_faces), len(assignments)), dtype=np.float32)
        matrix = np.zeros((len(detected_faces), len(assignments)), dtype=np.float32)
        for face_index, face in enumerate(detected_faces):
            face_embedding = np.asarray(face.embedding, dtype=np.float32)
            for assignment_index, assignment in enumerate(assignments):
                matrix[face_index, assignment_index] = cosine_similarity(face_embedding, assignment.reference_embedding)
        return matrix

    def greedy_match(
        self,
        similarity_matrix: np.ndarray,
        threshold: float = 0.45,
    ) -> dict[int, int]:
        if similarity_matrix.size == 0:
            return {}
        candidates: list[tuple[float, float, int, int]] = []
        for face_index in range(similarity_matrix.shape[0]):
            for assignment_index in range(similarity_matrix.shape[1]):
                similarity = float(similarity_matrix[face_index, assignment_index])
                assignment_threshold = float(self.active[assignment_index].similarity_threshold or threshold)
                if similarity >= assignment_threshold:
                    candidates.append((similarity, assignment_threshold, face_index, assignment_index))
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        matches: dict[int, int] = {}
        used_faces: set[int] = set()
        used_assignments: set[int] = set()
        for similarity, _, face_index, assignment_index in candidates:
            if face_index in used_faces or assignment_index in used_assignments:
                continue
            matches[face_index] = assignment_index
            used_faces.add(face_index)
            used_assignments.add(assignment_index)
        return matches
