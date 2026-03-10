import sys
import os

# Make sure Python can find your modules
sys.path.insert(0, os.getcwd())

# Load .env first
from dotenv import load_dotenv
load_dotenv()

try:
    from database.connection import get_db
    from models import Document, TextChunk, TableRecord, ImageAsset, EmailMessage, AuditLog, UserSession

    with get_db() as db:
        tables = {
            'documents':      db.query(Document).count(),
            'text_chunks':    db.query(TextChunk).count(),
            'table_records':  db.query(TableRecord).count(),
            'image_assets':   db.query(ImageAsset).count(),
            'email_messages': db.query(EmailMessage).count(),
            'audit_logs':     db.query(AuditLog).count(),
            'user_sessions':  db.query(UserSession).count(),
        }
        for name, count in tables.items():
            print(f'  {name:<20} {count} rows')
        print()
        print('SUCCESS — All 7 tables reachable via SQLAlchemy.')

except Exception as e:
    print(f'FAILED: {e}')
    import traceback
    traceback.print_exc()