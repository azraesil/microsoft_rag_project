#!/bin/bash
# ══════════════════════════════════════════════════════════
#  start.sh — First Aid RAG Asistanı Başlatıcı
#  Kullanım: ./start.sh
# ══════════════════════════════════════════════════════════

set -e

# Renk kodları
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "🚑  First Aid RAG Assistant"
echo "══════════════════════════════════"

# 1. Foundry Local sunucusu çalışıyor mu kontrol et
echo -e "${YELLOW}▶ Checking Foundry Local server...${NC}"
if foundry server status 2>/dev/null | grep -q "Ready"; then
    echo -e "${GREEN}✔ Foundry server is already running.${NC}"
else
    echo -e "${YELLOW}  Starting Foundry server in background...${NC}"
    foundry server start &
    # Sunucunun hazır olmasını bekle
    for i in {1..15}; do
        sleep 1
        if foundry server status 2>/dev/null | grep -q "Ready"; then
            echo -e "${GREEN}✔ Foundry server is ready.${NC}"
            break
        fi
        if [ $i -eq 15 ]; then
            echo -e "${RED}✘ Foundry server could not start. Please run: foundry server start${NC}"
            exit 1
        fi
    done
fi

# 2. Veritabanı var mı kontrol et
echo -e "${YELLOW}▶ Checking database...${NC}"
if [ -f "$SCRIPT_DIR/db/rag.db" ]; then
    echo -e "${GREEN}✔ Database found.${NC}"
else
    echo -e "${YELLOW}  Database not found. Running ingestion...${NC}"
    source "$SCRIPT_DIR/.venv/bin/activate"
    python "$SCRIPT_DIR/ingest.py" --file "$SCRIPT_DIR/data/merged_data.csv"
fi

# 3. Varsa eski app.py sürecini durdur
echo -e "${YELLOW}▶ Stopping any existing app processes...${NC}"
pkill -f "python app.py" 2>/dev/null || true
sleep 1

# 4. Uygulamayı başlat
echo -e "${YELLOW}▶ Starting Flask app...${NC}"
source "$SCRIPT_DIR/.venv/bin/activate"

echo ""
echo -e "${GREEN}══════════════════════════════════${NC}"
echo -e "${GREEN}  ✔ App running at: http://localhost:5001${NC}"
echo -e "${GREEN}  Press Ctrl+C to stop.${NC}"
echo -e "${GREEN}══════════════════════════════════${NC}"
echo ""

python "$SCRIPT_DIR/app.py"
