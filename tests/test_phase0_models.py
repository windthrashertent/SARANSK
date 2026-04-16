from shared.models import (
    MaterialCreate, MaterialResponse, ComplianceResult,
    ModerationResult, TrajectoryRequest, TrajectoryResponse,
    ModelVersionInfo, UserCreate, UserResponse,
    ClusteringResult, TimeEstimation,
)


class TestMaterialModels:
    def test_material_create_minimal(self):
        m = MaterialCreate(subject="Math", topic="Algebra", text_content="content")
        assert m.subject == "Math"
        assert m.is_generated is False
        assert m.media_descriptions == []

    def test_material_response_full(self):
        m = MaterialResponse(
            id=1, subject="S", topic="T", text_content="C",
            annotation="A", moderation_verdict="approved",
            source_url="http://x", file_type="docx",
            media_descriptions=["img1"], class_type="lecture",
            is_generated=False, has_previous=True, has_next=False,
            previous_material_id=None, cluster_parallel=2,
        )
        assert m.id == 1
        assert m.has_previous is True


class TestModerationModels:
    def test_moderation_result(self):
        cr = ComplianceResult(material_id=1, requirement_id=1, is_compliant=True, details="ok")
        mr = ModerationResult(
            material_id=1, overall_verdict="approved",
            compliant_count=1, total_count=1, results=[cr]
        )
        assert mr.compliant_count == 1
        assert len(mr.results) == 1


class TestTrajectoryModels:
    def test_request_defaults(self):
        r = TrajectoryRequest(subject="Физика")
        assert r.available_hours == 0.0
        assert r.preferred_complexity == "medium"

    def test_response(self):
        resp = TrajectoryResponse(
            subject="Math", materials=[], total_hours=5.0, description="plan"
        )
        assert resp.total_hours == 5.0


class TestOtherModels:
    def test_model_version_info(self):
        mv = ModelVersionInfo(model_name="clf", version=1, file_path="m/c.pkl")
        assert mv.metrics == {}

    def test_user_models(self):
        uc = UserCreate(username="admin", password="secret", role="admin")
        ur = UserResponse(id=1, username="admin", role="admin")
        assert uc.role == ur.role

    def test_clustering_result(self):
        cr = ClusteringResult(strategy="parallel", n_clusters=3, labels=[0, 1, 2])
        assert cr.silhouette == 0.0

    def test_time_estimation(self):
        te = TimeEstimation(material_id=1, estimated_hours=2.5)
        assert te.confidence == 0.0
