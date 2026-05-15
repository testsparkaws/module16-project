# module16-project
module16-project


## create ven


cp .env.example .env          # add your OPENAI_API_KEY
docker-compose up -d          # starts postgres, redis, minio
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload  # API at localhost:8000
# Swagger UI: http://localhost:8000/api/docs