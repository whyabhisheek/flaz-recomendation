# requirements.txt
# FlatZ AI Recommendation Service Dependencies

# FastAPI and ASGI
fastapi==0.104.1
uvicorn[standard]==0.24.0

# Database
asyncpg==0.29.0
psycopg2-binary==2.9.9

# Machine Learning
scikit-learn==1.3.2
numpy==1.24.4
pandas==2.1.4
scipy==1.11.4

# Data Processing
faker==20.1.0

# Utilities
pydantic==2.5.0
python-multipart==0.0.6
python-jose[cryptography]==3.3.0
passlib[bcrypt]==1.7.4
python-dotenv==1.0.0

# Serialization
joblib==1.3.2

# Testing
pytest==7.4.3
pytest-asyncio==0.21.1
httpx==0.25.2

# Development
black==23.11.0
flake8==6.1.0
isort==5.12.0

# Optional: For enhanced text processing
# nltk==3.8.1
# spacy==3.7.2