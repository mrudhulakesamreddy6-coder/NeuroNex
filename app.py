"""DisasterSync AI - Main Flask Backend + RFC 6455 WebSocket Server."""

from __future__ import annotations

import json
import logging
import os
import queue
from pathlib import Path
from typing import Any

from flask import Flask, Response, g, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import HTTPException

from backend.agents.analytics_agent import compute_analytics, export_analytics_csv, export_analytics_pdf
from backend.agents.driver_safety import evaluate_driver_safety
from backend.agents.escalation_agent import escalate_incident
from backend.agents.graph import run_incident_pipeline
from backend.agents.hospital_alert_agent import (
    check_hospital_alert_timeouts,
    escalate_hospital_alert,
    hospital_staff_acknowledge,
    list_hospital_alerts,
    process_delivery_webhook,
)
from backend.agents.location_agent import build_risk_heatmap, check_advance_road_warnings, find_nearby_services, identify_accident_prone_areas, recommend_safer_route
from backend.agents.offline_sync_agent import get_sync_logs, sync_offline_incidents
from backend.agents.resource_agent import advance_live_tracking, allocate_resources, hospital_respond, responder_respond
from backend.agents.road_prediction_agent import get_segment_risk_predictions, predict_and_detect_road_hazard
from backend.agents.voice_agent import get_voice_announcement, process_voice_command
from backend.auth import authenticate_user, create_token, mask_phone, register_user, require_auth
from backend.config import AUTHORISED_DISPATCH_CONNECTED, DEMO_MODE, ESCALATION_POLICIES, HOST, HTTP_PORT, WS_PORT
from backend.database import get_connection, init_db, log_audit, utc_now_iso
from backend.vision.detector import analyze_frame
from backend.ws_server import hub

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("disastersync")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def create_app(db_path: str | None = None) -> Flask:
    app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")
    CORS(app)
    app.config["DB_PATH"] = db_path
    init_db(db_path)

    def _db() -> str | None:
        return app.config.get("DB_PATH")

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException) -> tuple[Response, int]:
        return jsonify({"error": err.name, "detail": err.description}), err.code or 400

    @app.errorhandler(Exception)
    def handle_unexpected(err: Exception) -> tuple[Response, int]:
        if isinstance(err, HTTPException):
            return jsonify({"error": err.name, "detail": err.description}), err.code or 400
        logger.exception("Unhandled error: %s", err)
        return jsonify({"error": "Internal server error", "detail": str(err)}), 500

    @app.route("/")
    def serve_index() -> Any:
        return send_from_directory(str(STATIC_DIR), "index.html")

    @app.route("/api/health")
    def health() -> Response:
        return jsonify({
            "status": "ok",
            "service": "DisasterSync AI",
            "demo_mode": DEMO_MODE,
            "authorised_dispatch_connected": AUTHORISED_DISPATCH_CONNECTED,
            "ws_port": hub.port or WS_PORT,
            "ws_clients": hub.client_count(),
            "timestamp": utc_now_iso(),
        })

    # ---------------- Authentication & Preferences ----------------
    @app.route("/api/auth/login", methods=["POST"])
    def login() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        user, err = authenticate_user(data.get("email", ""), data.get("password", ""), db_path=_db())
        if err or not user:
            return jsonify({"error": err or "Invalid credentials"}), 401
        token = create_token(user)
        log_audit(str(user["id"]), user["role"], "USER_LOGIN", "user", str(user["id"]), {}, _db())
        return jsonify({"token": token, "user": user}), 200

    @app.route("/api/auth/register", methods=["POST"])
    def register() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        user, err = register_user(data, db_path=_db())
        if err or not user:
            return jsonify({"error": err or "Registration failed"}), 400
        token = create_token(user)
        return jsonify({"token": token, "user": user}), 201

    @app.route("/api/auth/me", methods=["GET"])
    @require_auth()
    def me() -> tuple[Response, int]:
        conn = get_connection(_db())
        try:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (g.current_user["sub"],)).fetchone()
            if not row:
                return jsonify({"error": "User not found"}), 404
            user = dict(row)
            user.pop("password_hash", None)
            user["emergency_contacts"] = json.loads(user.pop("emergency_contacts_json", "[]"))
            return jsonify({"user": user}), 200
        finally:
            conn.close()

    @app.route("/api/auth/preferences", methods=["PATCH"])
    @require_auth()
    def update_preferences() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        lang = data.get("language")
        contacts = data.get("emergency_contacts")
        conn = get_connection(_db())
        try:
            if lang in ("en", "te", "hi"):
                conn.execute("UPDATE users SET language = ? WHERE id = ?", (lang, g.current_user["sub"]))
            if isinstance(contacts, list):
                conn.execute("UPDATE users SET emergency_contacts_json = ? WHERE id = ?", (json.dumps(contacts), g.current_user["sub"]))
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (g.current_user["sub"],)).fetchone()
            user = dict(row)
            user.pop("password_hash", None)
            user["emergency_contacts"] = json.loads(user.pop("emergency_contacts_json", "[]"))
            return jsonify({"user": user}), 200
        finally:
            conn.close()

    # ---------------- Overview ----------------
    @app.route("/api/overview", methods=["GET"])
    @require_auth("view_dashboard")
    def overview() -> Response:
        analytics = compute_analytics(_db())
        hosp_data = list_hospital_alerts(check_timeouts=True, db_path=_db())
        conn = get_connection(_db())
        try:
            resources = [dict(r) for r in conn.execute("SELECT * FROM resources").fetchall()]
            hazards = [dict(r) for r in conn.execute("SELECT * FROM road_hazards ORDER BY created_at DESC LIMIT 20").fetchall()]
            telemetry = [dict(r) for r in conn.execute("SELECT * FROM sensor_telemetry ORDER BY id DESC LIMIT 10").fetchall()]
            notifications = [dict(r) for r in conn.execute("SELECT * FROM notifications ORDER BY id DESC LIMIT 25").fetchall()]
        finally:
            conn.close()
        return jsonify({
            "demo_mode": DEMO_MODE,
            "authorised_dispatch_connected": AUTHORISED_DISPATCH_CONNECTED,
            "summary": analytics["summary"],
            "severity_distribution": analytics["severity_distribution"],
            "active_incidents": analytics["recent_incidents"][:12],
            "resources": resources,
            "hazards": hazards,
            "recent_telemetry": telemetry,
            "recent_notifications": notifications,
            "hospital_alerts": hosp_data["alerts"],
            "hospital_alert_events": hosp_data["events"],
            "hospital_alert_status_counts": hosp_data["status_counts"],
            "hospital_alert_timeout_sec": hosp_data["timeout_sec"],
            "recent_agent_logs": analytics["recent_agent_logs"][:20],
        })

    # ---------------- Accident Detection & Smart SOS ----------------
    @app.route("/api/incidents/detect", methods=["POST"])
    @require_auth("trigger_sos")
    def detect_and_orchestrate() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        payload["user_id"] = g.current_user["sub"]
        payload["actor_role"] = g.current_user["role"]
        result = run_incident_pipeline(payload, db_path=_db())
        return jsonify(result), 201

    @app.route("/api/sos/trigger", methods=["POST"])
    @require_auth("trigger_sos")
    def trigger_sos() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        sos_payload = {
            "sos_manual": True,
            "source_type": "smart_sos",
            "device_type": "mobile",
            "title": data.get("title") or "Smart Emergency SOS Triggered",
            "lat": float(data.get("lat", 17.4418)),
            "lng": float(data.get("lng", 78.3720)),
            "impact_g": float(data.get("impact_g", 5.8)),
            "speed_kmph": float(data.get("speed_kmph", 0.0)),
            "speed_drop_kmph": float(data.get("speed_drop_kmph", 45.0)),
            "airbag_deployed": bool(data.get("airbag_deployed", False)),
            "weather": data.get("weather", "clear"),
            "low_light": bool(data.get("low_light", False)),
            "language": data.get("language") or g.current_user.get("language", "en"),
            "is_simulated": bool(data.get("is_simulated", True)),
            "requested_severity": data.get("requested_severity", "High"),
            "user_id": g.current_user["sub"],
            "actor_role": g.current_user["role"],
        }
        result = run_incident_pipeline(sos_payload, db_path=_db())
        return jsonify(result), 201

    @app.route("/api/incidents", methods=["GET"])
    @require_auth("view_dashboard")
    def list_incidents() -> Response:
        conn = get_connection(_db())
        try:
            rows = [dict(r) for r in conn.execute("SELECT * FROM incidents ORDER BY created_at DESC LIMIT 100").fetchall()]
            return jsonify({"incidents": rows})
        finally:
            conn.close()

    @app.route("/api/incidents/<incident_id>", methods=["GET"])
    @require_auth("view_dashboard")
    def get_incident(incident_id: str) -> tuple[Response, int]:
        conn = get_connection(_db())
        try:
            row = conn.execute("SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if not row:
                return jsonify({"error": "Incident not found"}), 404
            inc = dict(row)
            notifs = [dict(r) for r in conn.execute("SELECT * FROM notifications WHERE incident_id = ? ORDER BY id ASC", (incident_id,)).fetchall()]
            logs = [dict(r) for r in conn.execute("SELECT * FROM agent_logs WHERE incident_id = ? ORDER BY step_order ASC", (incident_id,)).fetchall()]
            nearby = find_nearby_services(inc["lat"], inc["lng"], db_path=_db())
            return jsonify({"incident": inc, "notifications": notifs, "agent_logs": logs, "nearby_services": nearby["grouped"]}), 200
        finally:
            conn.close()

    @app.route("/api/incidents/<incident_id>/verify", methods=["POST"])
    @require_auth("verify_incident")
    def human_verify_incident(incident_id: str) -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        decision = data.get("decision", "approve")  # approve | false_alert
        now = utc_now_iso()
        conn = get_connection(_db())
        try:
            inc = conn.execute("SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if not inc:
                return jsonify({"error": "Incident not found"}), 404
            if decision == "false_alert":
                conn.execute(
                    "UPDATE incidents SET verification_status = 'rejected_false_alert', status = 'false_alert', human_review_required = 0, updated_at = ? WHERE incident_id = ?",
                    (now, incident_id),
                )
            else:
                conn.execute(
                    "UPDATE incidents SET verification_status = 'verified', status = CASE WHEN status='pending_review' THEN 'open' ELSE status END, human_review_required = 0, updated_at = ? WHERE incident_id = ?",
                    (now, incident_id),
                )
            conn.commit()
            log_audit(str(g.current_user["sub"]), g.current_user["role"], "HUMAN_VERIFY_INCIDENT", "incident", incident_id, {"decision": decision}, _db())
            hub.broadcast("incident_verified", {"incident_id": incident_id, "decision": decision})
            return jsonify({"incident_id": incident_id, "decision": decision, "updated_at": now}), 200
        finally:
            conn.close()

    @app.route("/api/incidents/<incident_id>/resolve", methods=["POST"])
    @require_auth("verify_incident")
    def resolve_incident(incident_id: str) -> tuple[Response, int]:
        now = utc_now_iso()
        conn = get_connection(_db())
        try:
            inc = conn.execute("SELECT * FROM incidents WHERE incident_id = ?", (incident_id,)).fetchone()
            if not inc:
                return jsonify({"error": "Incident not found"}), 404
            conn.execute("UPDATE incidents SET status = 'resolved', resolved_at = ?, updated_at = ? WHERE incident_id = ?", (now, now, incident_id))
            # Release assigned and any incident-linked responders cleanly
            conn.execute(
                "UPDATE resources SET status = 'available', current_incident_id = NULL, updated_at = ? WHERE current_incident_id = ? OR id = ?",
                (now, incident_id, inc["assigned_resource_id"] or ""),
            )
            conn.commit()
            log_audit(str(g.current_user["sub"]), g.current_user["role"], "RESOLVE_INCIDENT", "incident", incident_id, {}, _db())
            hub.broadcast("incident_resolved", {"incident_id": incident_id})
            return jsonify({"incident_id": incident_id, "status": "resolved", "resolved_at": now}), 200
        finally:
            conn.close()

    # ---------------- Vision / Live Camera ----------------
    @app.route("/api/vision/analyze", methods=["POST"])
    @require_auth("view_dashboard")
    def vision_analyze() -> Response:
        data = request.get_json(silent=True) or {}
        res = analyze_frame(
            image_b64=data.get("image_b64"),
            scene_hint=data.get("scene_hint", "normal"),
            frame_idx=int(data.get("frame_idx", 0)),
            is_simulated=bool(data.get("is_simulated", True)),
        )
        return jsonify(res)

    # ---------------- Mobile + ESP32 IoT Telemetry & Driver Safety ----------------
    @app.route("/api/telemetry/submit", methods=["POST"])
    @require_auth("submit_telemetry")
    def submit_telemetry() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        safety = evaluate_driver_safety(data, db_path=_db())
        data["ignition_state"] = safety["ignition_state"]

        # Always persist telemetry + check if impact crosses accident threshold
        from backend.agents.accident_agent import detect_accident
        det = detect_accident(data, db_path=_db())
        pipeline_result = None
        if det["detected"] and bool(data.get("auto_trigger_pipeline", True)):
            data["user_id"] = g.current_user["sub"]
            data["actor_role"] = g.current_user["role"]
            pipeline_result = run_incident_pipeline(data, db_path=_db())

        hub.broadcast("telemetry_update", {
            "device_id": det["device_id"],
            "device_type": det["device_type"],
            "data_origin": det["data_origin"],
            "impact_g": det["telemetry"]["impact_g"],
            "speed_kmph": det["telemetry"]["speed_kmph"],
            "alcohol_bac": det["telemetry"]["alcohol_bac"],
            "ignition_state": safety["ignition_state"],
            "warnings_count": len(safety["warnings"]),
        })
        return jsonify({"telemetry": det, "driver_safety": safety, "incident_pipeline": pipeline_result}), 200

    @app.route("/api/driver-safety/analyze", methods=["POST"])
    @require_auth("submit_telemetry")
    def api_driver_safety() -> Response:
        data = request.get_json(silent=True) or {}
        res = evaluate_driver_safety(data, db_path=_db())
        return jsonify(res)

    @app.route("/api/telemetry/recent", methods=["GET"])
    @require_auth("view_dashboard")
    def recent_telemetry() -> Response:
        conn = get_connection(_db())
        try:
            rows = [dict(r) for r in conn.execute("SELECT * FROM sensor_telemetry ORDER BY id DESC LIMIT 30").fetchall()]
            return jsonify({"telemetry": rows})
        finally:
            conn.close()

    # ---------------- Resources, Allocation, Accept/Reject, Tracking, Escalation ----------------
    @app.route("/api/resources", methods=["GET"])
    @require_auth("view_dashboard")
    def get_resources() -> Response:
        lat = request.args.get("lat", type=float)
        lng = request.args.get("lng", type=float)
        if lat is not None and lng is not None:
            nearby = find_nearby_services(lat, lng, limit_per_type=10, db_path=_db())
            return jsonify(nearby)
        conn = get_connection(_db())
        try:
            rows = [dict(r) for r in conn.execute("SELECT * FROM resources").fetchall()]
            return jsonify({"resources": rows})
        finally:
            conn.close()

    @app.route("/api/resources/allocate", methods=["POST"])
    @require_auth("assign_resource")
    def api_allocate() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        inc_id = data.get("incident_id")
        conn = get_connection(_db())
        try:
            inc = conn.execute("SELECT * FROM incidents WHERE incident_id = ?", (inc_id,)).fetchone()
            if not inc:
                return jsonify({"error": "Incident not found"}), 404
        finally:
            conn.close()
        res = allocate_resources(inc_id, inc["lat"], inc["lng"], inc["severity"], db_path=_db())
        return jsonify(res), 200

    @app.route("/api/resources/respond", methods=["POST"])
    @require_auth("accept_reject_dispatch")
    def api_responder_respond() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res = responder_respond(
            incident_id=data.get("incident_id", ""),
            resource_id=data.get("resource_id", ""),
            action=data.get("action", "accept"),
            actor_id=str(g.current_user["sub"]),
            actor_role=g.current_user["role"],
            db_path=_db(),
        )
        code = 400 if res.get("error") else 200
        return jsonify(res), code

    @app.route("/api/resources/track", methods=["POST"])
    @require_auth("update_tracking")
    def api_track_step() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res = advance_live_tracking(
            incident_id=data.get("incident_id", ""),
            step_fraction=float(data.get("step_fraction", 0.30)),
            responder_lat=data.get("responder_lat"),
            responder_lng=data.get("responder_lng"),
            db_path=_db(),
        )
        if res.get("no_responder_available"):
            return jsonify(res), 409
        code = 400 if res.get("error") else 200
        return jsonify(res), code

    @app.route("/api/resources/hospital-respond", methods=["POST"])
    @require_auth("accept_reject_dispatch")
    def api_hospital_respond() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res = hospital_respond(
            incident_id=data.get("incident_id", ""),
            hospital_id=data.get("hospital_id", ""),
            response_status=data.get("response_status", "acknowledged"),
            actor_id=str(g.current_user["sub"]),
            actor_role=g.current_user["role"],
            db_path=_db(),
        )
        code = 400 if res.get("error") else 200
        return jsonify(res), code

    @app.route("/api/resources/escalate", methods=["POST"])
    @require_auth("escalate")
    def api_escalate() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res = escalate_incident(
            incident_id=data.get("incident_id", ""),
            reason=data.get("reason", "No responder acceptance within policy window"),
            db_path=_db(),
        )
        code = 400 if res.get("error") else 200
        return jsonify(res), code

    # ---------------- Road Prediction, Heatmap & Smart Routing ----------------
    @app.route("/api/road/detect", methods=["POST"])
    @require_auth("report_hazard")
    def api_road_detect() -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res = predict_and_detect_road_hazard(data, db_path=_db())
        return jsonify(res), 201

    @app.route("/api/road/hazards", methods=["GET"])
    @require_auth("view_dashboard")
    def api_road_hazards() -> Response:
        weather = request.args.get("weather", "clear")
        low_light = request.args.get("low_light", "false").lower() == "true"
        conn = get_connection(_db())
        try:
            hazards = [dict(r) for r in conn.execute("SELECT * FROM road_hazards ORDER BY created_at DESC LIMIT 50").fetchall()]
        finally:
            conn.close()
        segments = get_segment_risk_predictions(weather=weather, low_light=low_light, db_path=_db())
        return jsonify({"hazards": hazards, "predicted_segments": segments})

    @app.route("/api/road/heatmap", methods=["GET"])
    @require_auth("view_dashboard")
    def api_road_heatmap() -> Response:
        weather = request.args.get("weather", "clear")
        low_light = request.args.get("low_light", "false").lower() == "true"
        points = build_risk_heatmap(weather=weather, low_light=low_light, db_path=_db())
        return jsonify({"points": points, "weather": weather, "low_light": low_light})

    @app.route("/api/road/route", methods=["POST"])
    @require_auth("view_routes")
    def api_road_route() -> Response:
        data = request.get_json(silent=True) or {}
        res = recommend_safer_route(
            origin_lat=float(data.get("origin_lat", 17.4401)),
            origin_lng=float(data.get("origin_lng", 78.3489)),
            dest_lat=float(data.get("dest_lat", 17.4156)),
            dest_lng=float(data.get("dest_lng", 78.4128)),
            weather=data.get("weather", "clear"),
            low_light=bool(data.get("low_light", False)),
            traffic_level=data.get("traffic_level", "moderate"),
            db_path=_db(),
        )
        return jsonify(res)

    @app.route("/api/road/hotspots", methods=["GET"])
    @require_auth("view_dashboard")
    def api_road_hotspots() -> Response:
        return jsonify({"hotspots": identify_accident_prone_areas(db_path=_db())})

    @app.route("/api/road/advance-warnings", methods=["GET"])
    @require_auth("view_dashboard")
    def api_advance_warnings() -> Response:
        lat = request.args.get("lat", default=17.4418, type=float)
        lng = request.args.get("lng", default=78.3712, type=float)
        radius = request.args.get("radius_km", default=1.0, type=float)
        return jsonify(check_advance_road_warnings(lat, lng, radius_km=radius, db_path=_db()))

    # ---------------- Multilingual Voice Assistance ----------------
    @app.route("/api/voice/command", methods=["POST"])
    @require_auth("use_voice")
    def api_voice_command() -> Response:
        data = request.get_json(silent=True) or {}
        lang = data.get("language") or g.current_user.get("language", "en")
        lat = float(data.get("lat", 17.4418))
        lng = float(data.get("lng", 78.3712))
        res = process_voice_command(
            data.get("transcript", ""),
            language=lang,
            lat=lat,
            lng=lng,
            require_confirmation=bool(data.get("require_confirmation", False)),
            confirmed=bool(data.get("confirmed", False)),
            db_path=_db(),
        )

        sos_result = None
        if res["should_trigger_sos"] and bool(data.get("auto_execute_sos", True)):
            sos_result = run_incident_pipeline({
                "sos_manual": True,
                "source_type": "voice_sos",
                "title": f"Voice-Activated SOS ({lang.upper()})",
                "lat": lat,
                "lng": lng,
                "language": lang,
                "is_simulated": bool(data.get("is_simulated", True)),
                "user_id": g.current_user["sub"],
                "actor_role": g.current_user["role"],
            }, db_path=_db())
        res["sos_pipeline"] = sos_result
        return jsonify(res)

    @app.route("/api/voice/announce", methods=["POST"])
    @require_auth("use_voice")
    def api_voice_announce() -> Response:
        data = request.get_json(silent=True) or {}
        lang = data.get("language") or g.current_user.get("language", "en")
        event_key = data.get("event_key", "hospital_alert_sent")
        ann = get_voice_announcement(
            event_key,
            language=lang,
            incident_id=data.get("incident_id", ""),
            hospital=data.get("hospital", "Hospital"),
        )
        return jsonify(ann)

    # ---------------- Hospital Alert Delivery Tracking, Webhooks & Staff Ack ----------------
    @app.route("/api/hospital/alerts", methods=["GET"])
    @require_auth("view_hospital_alerts")
    def api_hospital_alerts() -> Response:
        hospital_id = request.args.get("hospital_id")
        incident_id = request.args.get("incident_id")
        if g.current_user.get("role") == "hospital" and not hospital_id and g.current_user.get("hospital_id"):
            # Hospital staff can filter to their hospital or view all if query param set
            pass
        data = list_hospital_alerts(hospital_id=hospital_id, incident_id=incident_id, check_timeouts=True, db_path=_db())
        return jsonify(data)

    @app.route("/api/hospital/alerts/<alert_uid>/acknowledge", methods=["POST"])
    @require_auth("hospital_acknowledge")
    def api_hospital_alert_ack(alert_uid: str) -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res, code = hospital_staff_acknowledge(
            alert_uid=alert_uid,
            decision=data.get("decision", ""),
            actor_user=g.current_user,
            reason=data.get("reason", ""),
            db_path=_db(),
        )
        return jsonify(res), code

    @app.route("/api/hospital/alerts/check-timeouts", methods=["POST"])
    @require_auth("view_hospital_alerts")
    def api_hospital_check_timeouts() -> Response:
        data = request.get_json(silent=True) or {}
        expired = check_hospital_alert_timeouts(
            force_expire_alert_uid=data.get("force_expire_alert_uid"),
            db_path=_db(),
        )
        return jsonify({"expired_count": len(expired), "expired_alerts": expired})

    @app.route("/api/hospital/alerts/<alert_uid>/escalate", methods=["POST"])
    @require_auth("escalate_hospital_alert")
    def api_hospital_alert_escalate(alert_uid: str) -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        res, code = escalate_hospital_alert(
            alert_uid=alert_uid,
            target_hospital_id=data.get("target_hospital_id"),
            actor_id=str(g.current_user["sub"]),
            actor_role=g.current_user["role"],
            db_path=_db(),
        )
        return jsonify(res), code

    @app.route("/api/webhooks/delivery", methods=["POST"])
    def api_delivery_webhook() -> tuple[Response, int]:
        """
        Delivery status webhook endpoint for SMS/Email/Push providers.
        Never marks an alert Delivered without explicit provider webhook confirmation.
        """
        data = request.get_json(silent=True) or {}
        secret = request.headers.get("X-DisasterSync-Webhook-Secret")
        res, code = process_delivery_webhook(data, webhook_secret=secret, db_path=_db())
        return jsonify(res), code

    # ---------------- Offline Sync ----------------
    @app.route("/api/offline/sync", methods=["POST"])
    @require_auth("manage_offline")
    def api_offline_sync() -> Response:
        data = request.get_json(silent=True) or {}
        items = data.get("items") or []
        res = sync_offline_incidents(items, user_id=g.current_user["sub"], actor_role=g.current_user["role"], db_path=_db())
        return jsonify(res)

    @app.route("/api/offline/logs", methods=["GET"])
    @require_auth("view_dashboard")
    def api_offline_logs() -> Response:
        return jsonify({"logs": get_sync_logs(_db())})

    # ---------------- Notifications & Analytics ----------------
    @app.route("/api/notifications", methods=["GET"])
    @require_auth("view_dashboard")
    def api_notifications() -> Response:
        conn = get_connection(_db())
        try:
            rows = [dict(r) for r in conn.execute("SELECT * FROM notifications ORDER BY id DESC LIMIT 100").fetchall()]
            return jsonify({"notifications": rows})
        finally:
            conn.close()

    @app.route("/api/analytics", methods=["GET"])
    @require_auth("view_analytics")
    def api_analytics() -> Response:
        return jsonify(compute_analytics(_db()))

    @app.route("/api/analytics/export/csv", methods=["GET"])
    @require_auth("export_reports")
    def api_export_csv() -> Response:
        csv_text = export_analytics_csv(_db())
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=disastersync_analytics.csv"},
        )

    @app.route("/api/analytics/export/pdf", methods=["GET"])
    @require_auth("export_reports")
    def api_export_pdf() -> Response:
        pdf_bytes = export_analytics_pdf(_db())
        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": "attachment; filename=disastersync_report.pdf"},
        )

    # ---------------- Admin & RBAC ----------------
    @app.route("/api/admin/users", methods=["GET"])
    @require_auth("*")
    def api_admin_users() -> Response:
        conn = get_connection(_db())
        try:
            rows = []
            for r in conn.execute("SELECT id, name, email, phone, role, language, consent_accepted, consent_timestamp, created_at FROM users ORDER BY id ASC").fetchall():
                item = dict(r)
                item["phone_masked"] = mask_phone(item.get("phone", ""))
                rows.append(item)
            return jsonify({"users": rows})
        finally:
            conn.close()

    @app.route("/api/admin/users/<int:user_id>/role", methods=["PATCH"])
    @require_auth("*")
    def api_admin_update_role(user_id: int) -> tuple[Response, int]:
        data = request.get_json(silent=True) or {}
        role = data.get("role", "driver")
        if role not in ("admin", "operator", "responder", "hospital", "driver"):
            return jsonify({"error": "Invalid role"}), 400
        conn = get_connection(_db())
        try:
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
            conn.commit()
            log_audit(str(g.current_user["sub"]), g.current_user["role"], "UPDATE_USER_ROLE", "user", str(user_id), {"role": role}, _db())
            return jsonify({"id": user_id, "role": role}), 200
        finally:
            conn.close()

    @app.route("/api/admin/policies", methods=["GET", "POST"])
    @require_auth("*")
    def api_admin_policies() -> Response:
        conn = get_connection(_db())
        try:
            if request.method == "POST":
                data = request.get_json(silent=True) or {}
                if "escalation" in data:
                    conn.execute(
                        "INSERT OR REPLACE INTO system_policies (key, value_json, updated_at) VALUES ('escalation', ?, ?)",
                        (json.dumps(data["escalation"]), utc_now_iso()),
                    )
                    conn.commit()
                    log_audit(str(g.current_user["sub"]), g.current_user["role"], "UPDATE_ESCALATION_POLICY", "policy", "escalation", data["escalation"], _db())
                if "hospital_alerts" in data:
                    conn.execute(
                        "INSERT OR REPLACE INTO system_policies (key, value_json, updated_at) VALUES ('hospital_alerts', ?, ?)",
                        (json.dumps(data["hospital_alerts"]), utc_now_iso()),
                    )
                    conn.commit()
                    log_audit(str(g.current_user["sub"]), g.current_user["role"], "UPDATE_HOSPITAL_ALERT_POLICY", "policy", "hospital_alerts", data["hospital_alerts"], _db())
            rows = conn.execute("SELECT * FROM system_policies").fetchall()
            policies = {r["key"]: json.loads(r["value_json"]) for r in rows}
            if "escalation" not in policies:
                policies["escalation"] = ESCALATION_POLICIES
            return jsonify({"policies": policies})
        finally:
            conn.close()

    @app.route("/api/admin/reset-resources", methods=["POST"])
    @require_auth("run_demo")
    def api_reset_resources() -> Response:
        """Reset resource statuses/coordinates to initial positions for repeatable hackathon demos."""
        defaults = [
            ("AMB-101", 17.4445, 78.3772),
            ("AMB-102", 17.4268, 78.4125),
            ("AMB-103", 17.4401, 78.3489),
            ("POL-301", 17.4492, 78.3820),
            ("POL-302", 17.4310, 78.3340),
            ("FIRE-401", 17.4480, 78.3915),
        ]
        now = utc_now_iso()
        conn = get_connection(_db())
        try:
            for rid, lat, lng in defaults:
                conn.execute("UPDATE resources SET status = 'available', current_incident_id = NULL, lat = ?, lng = ?, updated_at = ? WHERE id = ?", (lat, lng, now, rid))
            conn.commit()
        finally:
            conn.close()
        hub.broadcast("resources_reset", {"timestamp": now})
        return jsonify({"status": "reset", "timestamp": now})

    # ---------------- Real-time SSE stream fallback ----------------
    @app.route("/api/stream")
    def sse_stream() -> Response:
        q = hub.register_sse()

        def gen() -> Any:
            try:
                yield f"data: {json.dumps({'event': 'sse_connected', 'data': {'status': 'online'}})}\n\n"
                while True:
                    try:
                        msg = q.get(timeout=15)
                        yield f"data: {msg}\n\n"
                    except queue.Empty:
                        yield ": keepalive\n\n"
            finally:
                hub.unregister_sse(q)

        return Response(gen(), mimetype="text/event-stream")

    return app


app = create_app()


if __name__ == "__main__":
    try:
        ws_port = hub.start_ws_server(HOST, WS_PORT)
        logger.info("WebSocket server listening on ws://%s:%s", HOST, ws_port)
    except OSError as exc:
        logger.warning("Could not bind WS port %s (%s); SSE fallback remains active.", WS_PORT, exc)
    logger.info("DisasterSync AI HTTP server starting on http://%s:%s", HOST, HTTP_PORT)
    app.run(host=HOST, port=HTTP_PORT, debug=False, threaded=True)
