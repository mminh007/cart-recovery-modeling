#!/usr/bin/env bash
# Native vast.ai MLOps bootstrap script (PostgreSQL + MLflow + Airflow)
#
# Usage on vast.ai Linux container:
#   REPO_DIR=/workspace/fine-tuning bash scripts/vast_mlops_up.sh
#
# Windows SSH tunnel example after startup:
#   ssh -p <PORT> root@<IP> -L 8081:127.0.0.1:8081 -L 5000:127.0.0.1:5000
#
# Optional environment variables (can also be placed in ${REPO_DIR}/.env):
#   REPO_DIR              (default: /workspace/fine-tuning)
#   POSTGRES_USER         (default: airflow)
#   POSTGRES_PASSWORD     (default: airflow)
#   POSTGRES_DB           (default: airflow)
#   MLFLOW_PORT           (default: 5000)
#   AIRFLOW_PORT          (default: 8081)
#   AIRFLOW_ADMIN_USER    (default: admin)
#   AIRFLOW_ADMIN_PASSWORD(default: admin)
#   AIRFLOW_ADMIN_EMAIL   (default: admin@example.com)
#   VAST_SSH_HOST         (default: root@<IP>)
#   VAST_SSH_PORT         (default: <PORT>)

set -euo pipefail

REPO_DIR="${REPO_DIR:-/workspace/fine-tuning}"
if [ ! -d "${REPO_DIR}" ]; then
    echo "[Error] REPO_DIR does not exist: ${REPO_DIR}" >&2
    exit 1
fi
cd "${REPO_DIR}"

# Load .env if present (do not fail if absent; strip Windows CRLF line endings)
if [ -f "${REPO_DIR}/.env" ]; then
    echo "[Setup] Loading environment from ${REPO_DIR}/.env"
    set -a
    # shellcheck disable=SC1090
    source <(sed 's/\r$//' "${REPO_DIR}/.env")
    set +a
fi

# Defaults matching docker-compose.yml and Sprint 02 contracts
POSTGRES_USER="${POSTGRES_USER:-airflow}"
POSTGRES_PASSWORD="${POSTGRES_PASSWORD:-airflow}"
POSTGRES_DB="${POSTGRES_DB:-airflow}"
MLFLOW_PORT="${MLFLOW_PORT:-5000}"
AIRFLOW_PORT="${AIRFLOW_PORT:-8081}"
AIRFLOW_ADMIN_USER="${AIRFLOW_ADMIN_USER:-admin}"
AIRFLOW_ADMIN_PASSWORD="${AIRFLOW_ADMIN_PASSWORD:-admin}"
AIRFLOW_ADMIN_EMAIL="${AIRFLOW_ADMIN_EMAIL:-admin@example.com}"

export AIRFLOW_HOME="${AIRFLOW_HOME:-${REPO_DIR}/.airflow_home}"
export AIRFLOW__CORE__EXECUTOR="LocalExecutor"
export AIRFLOW__CORE__LOAD_EXAMPLES="False"
export AIRFLOW__CORE__DAGS_FOLDER="${REPO_DIR}/dags"
export AIRFLOW__LOGGING__BASE_LOG_FOLDER="${REPO_DIR}/airflow_logs"
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN="postgresql+psycopg2://${POSTGRES_USER}:${POSTGRES_PASSWORD}@127.0.0.1:5432/${POSTGRES_DB}"
export PYTHONPATH="${REPO_DIR}"
export REPO_ROOT="${REPO_DIR}"
export DATA_ROOT="${DATA_ROOT:-${REPO_DIR}/data}"
export MODEL_ROOT="${MODEL_ROOT:-${REPO_DIR}/models}"
export MLFLOW_TRACKING_URI="http://127.0.0.1:${MLFLOW_PORT}"

mkdir -p "${REPO_DIR}/mlruns" \
         "${REPO_DIR}/mlartifacts" \
         "${REPO_DIR}/airflow_logs" \
         "${REPO_DIR}/logs" \
         "${AIRFLOW_HOME}"

# Install PostgreSQL if missing
if ! command -v psql >/dev/null 2>&1 || ! command -v pg_isready >/dev/null 2>&1; then
    echo "[Setup] Installing PostgreSQL..."
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    apt-get install -y -qq postgresql postgresql-client libpq-dev
fi

# Ensure PostgreSQL listens strictly on 127.0.0.1:5432
PG_CONF="$(find /etc/postgresql -name postgresql.conf 2>/dev/null | head -n 1 || true)"
if [ -n "${PG_CONF}" ]; then
    if grep -qE "^#?listen_addresses\s*=" "${PG_CONF}"; then
        sed -i -E "s|^#?listen_addresses\s*=.*|listen_addresses = '127.0.0.1'|" "${PG_CONF}"
    else
        echo "listen_addresses = '127.0.0.1'" >> "${PG_CONF}"
    fi
fi

PG_HBA="$(find /etc/postgresql -name pg_hba.conf 2>/dev/null | head -n 1 || true)"
if [ -n "${PG_HBA}" ] && ! grep -qE '^[[:space:]]*host[[:space:]].*127\.0\.0\.1/32' "${PG_HBA}"; then
    echo "host all all 127.0.0.1/32 md5" >> "${PG_HBA}"
fi

echo "[Postgres] Ensuring PostgreSQL service is running on 127.0.0.1:5432..."
service postgresql restart || service postgresql start

for _ in $(seq 1 30); do
    if pg_isready -h 127.0.0.1 -p 5432 >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
pg_isready -h 127.0.0.1 -p 5432

# Idempotently create airflow role and database using safe psql -v variable binding
runuser -u postgres -- psql -v ON_ERROR_STOP=1 \
    -v db_user="${POSTGRES_USER}" \
    -v db_pass="${POSTGRES_PASSWORD}" \
    -v db_name="${POSTGRES_DB}" <<'SQL'
SELECT format('CREATE ROLE %I WITH LOGIN PASSWORD %L', :'db_user', :'db_pass')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'db_user')\gexec

SELECT format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :'db_user', :'db_pass')
WHERE EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'db_user')\gexec

SELECT format('CREATE DATABASE %I OWNER %I', :'db_name', :'db_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'db_name')\gexec

SELECT format('GRANT ALL PRIVILEGES ON DATABASE %I TO %I', :'db_name', :'db_user')\gexec
SQL

# Install Python package extras + pinned Airflow with matching constraints
PY_VER="$( (python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")' || python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")') 2>/dev/null )"
CONSTRAINT_URL="https://raw.githubusercontent.com/apache/airflow/constraints-2.8.1/constraints-${PY_VER}.txt"
echo "[Setup] Installing project extras [ml,mlops] and apache-airflow==2.8.1 (Python ${PY_VER})..."
pip install -q -e ".[ml,mlops]"
pip install -q "apache-airflow==2.8.1" "psycopg2-binary>=2.9.9" --constraint "${CONSTRAINT_URL}"

is_pid_running() {
    local pid_file="$1"
    if [ -f "${pid_file}" ]; then
        local pid
        pid="$(cat "${pid_file}")"
        if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

# Start MLflow server on 127.0.0.1:5000 with --serve-artifacts (portable URIs)
MLFLOW_PID_FILE="${AIRFLOW_HOME}/mlflow.pid"
if is_pid_running "${MLFLOW_PID_FILE}"; then
    echo "[MLflow] Already running (PID $(cat "${MLFLOW_PID_FILE}"))."
else
    echo "[MLflow] Starting server on 127.0.0.1:${MLFLOW_PORT}..."
    nohup mlflow server \
        --host 127.0.0.1 \
        --port "${MLFLOW_PORT}" \
        --backend-store-uri "sqlite:///${REPO_DIR}/mlruns/mlflow.db" \
        --serve-artifacts \
        --artifacts-destination "${REPO_DIR}/mlartifacts" \
        > "${REPO_DIR}/logs/mlflow.log" 2>&1 &
    echo $! > "${MLFLOW_PID_FILE}"
fi

# Restore pushed PostgreSQL Airflow metadata dump (rental #2+) before migrations
if [ -f "${REPO_DIR}/.sync_tmp/airflow_pg.sql" ]; then
    echo "[Postgres] Restoring pushed Airflow metadata from .sync_tmp/airflow_pg.sql..."
    PGPASSWORD="${POSTGRES_PASSWORD}" psql -v ON_ERROR_STOP=1 \
        -h 127.0.0.1 \
        -U "${POSTGRES_USER}" \
        -d "${POSTGRES_DB}" \
        -f "${REPO_DIR}/.sync_tmp/airflow_pg.sql"
    rm -rf "${REPO_DIR}/.sync_tmp"
fi

# Migrate Airflow DB and idempotently create admin user
echo "[Airflow] Running airflow db migrate..."
airflow db migrate

if ! airflow users list -o plain 2>/dev/null | awk 'NR>1 {print $2}' | grep -Fxq "${AIRFLOW_ADMIN_USER}"; then
    echo "[Airflow] Creating admin user '${AIRFLOW_ADMIN_USER}'..."
    airflow users create \
        --username "${AIRFLOW_ADMIN_USER}" \
        --password "${AIRFLOW_ADMIN_PASSWORD}" \
        --firstname "Vast" \
        --lastname "Admin" \
        --role "Admin" \
        --email "${AIRFLOW_ADMIN_EMAIL}" || true
else
    echo "[Airflow] Admin user '${AIRFLOW_ADMIN_USER}' already exists."
fi

# Start Airflow scheduler
SCHEDULER_PID_FILE="${AIRFLOW_HOME}/scheduler.pid"
if is_pid_running "${SCHEDULER_PID_FILE}"; then
    echo "[Airflow] Scheduler already running (PID $(cat "${SCHEDULER_PID_FILE}"))."
else
    echo "[Airflow] Starting scheduler..."
    nohup airflow scheduler \
        > "${REPO_DIR}/logs/airflow_scheduler.log" 2>&1 &
    echo $! > "${SCHEDULER_PID_FILE}"
fi

# Start Airflow webserver on 127.0.0.1:8081
WEBSERVER_PID_FILE="${AIRFLOW_HOME}/webserver.pid"
if is_pid_running "${WEBSERVER_PID_FILE}"; then
    echo "[Airflow] Webserver already running (PID $(cat "${WEBSERVER_PID_FILE}"))."
else
    echo "[Airflow] Starting webserver on 127.0.0.1:${AIRFLOW_PORT}..."
    nohup airflow webserver \
        --hostname 127.0.0.1 \
        --port "${AIRFLOW_PORT}" \
        > "${REPO_DIR}/logs/airflow_webserver.log" 2>&1 &
    echo $! > "${WEBSERVER_PID_FILE}"
fi

# Verify all 3 background processes stayed alive after startup
verify_pid_alive() {
    local name="$1"
    local pid_file="$2"
    local log_file="$3"
    if ! is_pid_running "${pid_file}"; then
        echo "[Error] ${name} failed to stay running (PID file: ${pid_file}). Last 50 log lines:" >&2
        if [ -f "${log_file}" ]; then
            tail -n 50 "${log_file}" >&2
        else
            echo "(log file missing: ${log_file})" >&2
        fi
        exit 1
    fi
}

sleep 3
verify_pid_alive "MLflow" "${MLFLOW_PID_FILE}" "${REPO_DIR}/logs/mlflow.log"
verify_pid_alive "Airflow scheduler" "${SCHEDULER_PID_FILE}" "${REPO_DIR}/logs/airflow_scheduler.log"
verify_pid_alive "Airflow webserver" "${WEBSERVER_PID_FILE}" "${REPO_DIR}/logs/airflow_webserver.log"

SSH_HOST_LABEL="${VAST_SSH_HOST:-root@<IP>}"
SSH_PORT_LABEL="${VAST_SSH_PORT:-<PORT>}"

echo "=================================================================="
echo " Native MLOps Stack Started (localhost-only bindings)"
echo "------------------------------------------------------------------"
echo " PostgreSQL : 127.0.0.1:5432 (db=${POSTGRES_DB}, user=${POSTGRES_USER})"
echo " MLflow     : http://127.0.0.1:${MLFLOW_PORT} (--serve-artifacts)"
echo " Airflow    : http://127.0.0.1:${AIRFLOW_PORT} (LocalExecutor)"
echo " PID files  : ${AIRFLOW_HOME}/{mlflow,scheduler,webserver}.pid"
echo " Logs       : ${REPO_DIR}/logs/{mlflow,airflow_scheduler,airflow_webserver}.log"
echo "------------------------------------------------------------------"
echo " Open from Windows PowerShell via SSH tunnel:"
echo "   ssh -p ${SSH_PORT_LABEL} ${SSH_HOST_LABEL} -L ${AIRFLOW_PORT}:127.0.0.1:${AIRFLOW_PORT} -L ${MLFLOW_PORT}:127.0.0.1:${MLFLOW_PORT}"
echo "=================================================================="
