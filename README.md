# DisasterSync AI

**Intelligent Multi-Agent AI System for Predictive Road Safety, Accident Detection and Automated Emergency Response Coordination**

## Quick Start

1. **Install dependencies** (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run the application**:
   ```powershell
   python app.py
   ```
   - Dashboard & REST API: `http://127.0.0.1:5000`
   - Real-time WebSocket server: `ws://127.0.0.1:5001` (with automatic SSE fallback at `/api/stream`)

3. **Run the automated end-to-end test suite** (verifies all 11 agents, safety invariants, RBAC, exports, and all 8 scenarios):
   ```powershell
   python -m unittest discover -s tests -v
   ```

## Demo Accounts (RBAC)

| Role | Email | Password |
| :--- | :--- | :--- |
| Admin | `admin@disastersync.ai` | `Admin@123` |
| Operator | `operator@disastersync.ai` | `Operator@123` |
| Responder | `responder@disastersync.ai` | `Responder@123` |
| Driver | `driver@disastersync.ai` | `Driver@123` |

## Safety & Demo Disclosures
- **Mock Emergency Integrations**: SMS, Firebase, and Hospital notifications operate strictly in `[DEMO MOCK]` mode. No live emergency calls or dispatches are sent without authorised service integration.
- **Simulated vs. Real Data**: Every incident, telemetry sample, and road hazard explicitly tags whether it originates from simulated inputs or real browser GPS/camera/sensor feeds.
- **Driver Safety Guarantee**: The Driver Safety Module never applies sudden automatic braking or unsafe moving-vehicle shutdown. The simulated alcohol ignition interlock only engages pre-start while stationary (`speed_kmph == 0`).

## Architecture
- **11 AI Agents orchestrated via a LangGraph-compatible `StateGraph`** (`backend/agents/graph.py`):
  1. Accident Detection Agent (`accident_agent.py`)
  2. Verification Agent (`verification_agent.py`)
  3. Severity Agent (`severity_agent.py`)
  4. Location Agent (`location_agent.py`)
  5. Resource Agent (`resource_agent.py`)
  6. Communication Agent (`communication_agent.py`)
  7. Escalation Agent (`escalation_agent.py`)
  8. Road Prediction Agent (`road_prediction_agent.py`)
  9. Voice Assistance Agent (`voice_agent.py` — English, Telugu, Hindi)
  10. Offline Sync Agent (`offline_sync_agent.py`)
  11. Analytics Agent (`analytics_agent.py` — CSV & ReportLab PDF exports)
- **Driver Safety Module** (`backend/agents/driver_safety.py`)
- **OpenCV + PyTorch Vision Detector** (`backend/vision/detector.py`) with CLAHE low-light enhancement
- **React.js Multilingual Dashboard** (`static/`) with offline-resilient runtime, OpenStreetMap corridor visualization, Web Speech STT/TTS, and an interactive **8-Scenario Demo Runner**.
