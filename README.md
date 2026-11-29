# Flask API Template - Clean Architecture

Production-ready Flask REST API template dengan **Clean Code Architecture**. Cocok untuk backend application, ML deployment, dan REST API development.

## Model Development

The Big Five personality prediction model (Swin Transformer + Multi-Frame + Ada-DF, 10 experimental stages) is developed in [`research/`](research/). See [research/README.md](research/README.md) for the method, data setup and how to reproduce the experiments.

## Study Case
**Student Management & GPA Prediction System**

Contoh implementasi lengkap dengan:
- CRUD operations untuk students
- ML prediction service untuk GPA
- Clean architecture dengan layer separation yang jelas
- Validation, error handling, dan response standardization

## Arsitektur Clean Code

Template ini menggunakan **Clean Architecture** dengan pemisahan layer yang jelas:

```
┌─────────────────────────────────────────┐
│   Presentation Layer (Controllers)      │  ← HTTP/REST API
├─────────────────────────────────────────┤
│   Business Logic Layer (Services)       │  ← Domain logic
├─────────────────────────────────────────┤
│   Data Access Layer (Repositories)      │  ← Persistence
├─────────────────────────────────────────┤
│   Domain Layer (Models/Entities)        │  ← Core business objects
└─────────────────────────────────────────┘
```

### Struktur Folder

```
flask-api-template/
├── app/
│   ├── __init__.py                      # Application factory
│   │
│   ├── models/                          # DOMAIN LAYER
│   │   ├── __init__.py
│   │   └── student.py                   # Student entity
│   │
│   ├── repositories/                    # DATA ACCESS LAYER
│   │   ├── __init__.py
│   │   └── student_repository.py        # Student data access
│   │
│   ├── services/                        # BUSINESS LOGIC LAYER
│   │   ├── __init__.py
│   │   └── student_service.py           # Student business logic
│   │
│   ├── ml/                              # ML SERVICE LAYER
│   │   ├── __init__.py
│   │   └── prediction_service.py        # GPA prediction service
│   │
│   ├── api/                             # PRESENTATION LAYER
│   │   ├── __init__.py                  # API Blueprint
│   │   ├── controllers/                 # HTTP controllers
│   │   │   ├── __init__.py
│   │   │   ├── student_controller.py
│   │   │   └── prediction_controller.py
│   │   └── schemas/                     # DTOs & validation
│   │       ├── __init__.py
│   │       └── student_schema.py
│   │
│   └── utils/                           # UTILITIES
│       ├── __init__.py
│       ├── response.py
│       └── exceptions.py
│
├── ml_models/                           # Trained ML models
├── uploads/                             # Upload folder
├── tests/                               # Unit & integration tests
├── docs/                                # Documentation
├── config.py                            # Configuration
├── main.py                              # Entry point
├── requirements.txt                     # Dependencies
├── .env.example                         # Environment template
├── .gitignore
└── LICENSE                              # MIT License
```

### Layer Explanation

#### 1. Domain Layer (Models)
- **Pure business entities**
- Tidak tergantung pada database atau framework
- Contoh: `Student` model

#### 2. Data Access Layer (Repositories)
- **Abstraksi persistence**
- Handle CRUD operations
- Mudah diganti (in-memory → SQLAlchemy → MongoDB)
- Contoh: `StudentRepository`

#### 3. Business Logic Layer (Services)
- **Business rules & validations**
- Orchestration logic
- Independen dari HTTP/REST
- Contoh: `StudentService`

#### 4. Presentation Layer (Controllers)
- **Handle HTTP requests/responses**
- Input validation dengan schemas
- Call service layer
- Format responses
- Contoh: `student_controller.py`

#### 5. Schema/DTO Layer
- **Data Transfer Objects**
- Request validation
- Response serialization
- Menggunakan Marshmallow
- Contoh: `StudentSchema`

## Quick Start

### 1. Clone & Setup

```bash
# Clone repository
git clone <repository-url>
cd flask-api-template

# Buat virtual environment
python -m venv venv

# Aktivasi (Windows)
venv\Scripts\activate

# Aktivasi (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Konfigurasi

```bash
# Copy environment template
cp .env.example .env

# Edit .env sesuai kebutuhan (optional untuk development)
```

### 3. Jalankan

```bash
python main.py
```

Server berjalan di: **http://localhost:5000**

### 4. Test API

Buka browser atau gunakan curl:
```bash
# Health check
curl http://localhost:5000/health

# API info
curl http://localhost:5000/api/
```

## API Endpoints

### Root Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Welcome message & info |
| GET | `/health` | Health check |
| GET | `/api/` | API documentation |

### Student Management (CRUD)
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/students` | Get all students |
| GET | `/api/students/<id>` | Get student by ID |
| POST | `/api/students` | Create new student |
| PUT | `/api/students/<id>` | Update student |
| DELETE | `/api/students/<id>` | Delete student |
| GET | `/api/students/statistics` | Get statistics |

### ML Prediction
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict/gpa` | Predict student GPA |
| POST | `/api/predict/batch` | Batch GPA prediction |

## Contoh Penggunaan

### 1. Create Student

```bash
curl -X POST http://localhost:5000/api/students \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Jane Smith",
    "email": "jane@example.com",
    "study_hours": 25.5,
    "attendance_rate": 90.0
  }'
```

**Response:**
```json
{
  "success": true,
  "message": "Student berhasil dibuat",
  "data": {
    "id": 1,
    "name": "Jane Smith",
    "email": "jane@example.com",
    "study_hours": 25.5,
    "attendance_rate": 90.0,
    "gpa": null,
    "created_at": "2024-01-15T10:30:00",
    "updated_at": "2024-01-15T10:30:00"
  }
}
```

### 2. Get All Students

```bash
curl http://localhost:5000/api/students
```

**Response:**
```json
{
  "success": true,
  "message": "Berhasil mengambil 2 students",
  "data": [
    {
      "id": 1,
      "name": "Jane Smith",
      "email": "jane@example.com",
      "study_hours": 25.5,
      "attendance_rate": 90.0,
      "gpa": null,
      "created_at": "2024-01-15T10:30:00",
      "updated_at": "2024-01-15T10:30:00"
    }
  ]
}
```

### 3. Predict GPA

```bash
curl -X POST http://localhost:5000/api/predict/gpa \
  -H "Content-Type: application/json" \
  -d '{
    "study_hours": 25.0,
    "attendance_rate": 90.0
  }'
```

**Response:**
```json
{
  "success": true,
  "message": "Prediksi berhasil",
  "data": {
    "predicted_gpa": 3.36,
    "study_hours": 25.0,
    "attendance_rate": 90.0,
    "confidence": 0.95,
    "model_version": "1.0.0-simple",
    "explanation": "Excellent performance! Study hours dan attendance sangat baik."
  }
}
```

### 4. Update Student

```bash
curl -X PUT http://localhost:5000/api/students/1 \
  -H "Content-Type: application/json" \
  -d '{
    "gpa": 3.36,
    "study_hours": 28.0
  }'
```

## Cara Menambahkan Fitur Baru

### Ikuti Clean Architecture Pattern

#### 1. Buat Model (Domain Layer)
```python
# app/models/book.py
from dataclasses import dataclass
from typing import Optional

@dataclass
class Book:
    title: str
    author: str
    isbn: str
    id: Optional[int] = None
```

#### 2. Buat Repository (Data Access Layer)
```python
# app/repositories/book_repository.py
from typing import List, Optional
from app.models.book import Book

class BookRepository:
    def __init__(self):
        self._storage = {}
        self._current_id = 1

    def create(self, book: Book) -> Book:
        book.id = self._current_id
        self._storage[self._current_id] = book
        self._current_id += 1
        return book

    def find_by_id(self, book_id: int) -> Optional[Book]:
        return self._storage.get(book_id)

book_repository = BookRepository()
```

#### 3. Buat Service (Business Logic Layer)
```python
# app/services/book_service.py
from app.models.book import Book
from app.repositories.book_repository import book_repository

class BookService:
    def __init__(self, repository=None):
        self.repository = repository or book_repository

    def create_book(self, data: dict) -> Book:
        # Business validations
        if not data.get('isbn'):
            raise ValueError("ISBN wajib diisi")

        book = Book(
            title=data['title'],
            author=data['author'],
            isbn=data['isbn']
        )
        return self.repository.create(book)

book_service = BookService()
```

#### 4. Buat Schema (Validation Layer)
```python
# app/api/v1/schemas/book_schema.py
from marshmallow import Schema, fields, validate

class BookSchema(Schema):
    id = fields.Int(dump_only=True)
    title = fields.Str(required=True, validate=validate.Length(min=1))
    author = fields.Str(required=True)
    isbn = fields.Str(required=True)

book_schema = BookSchema()
```

#### 5. Buat Controller (Presentation Layer)
```python
# app/api/v1/controllers/book_controller.py
from flask import request
from marshmallow import ValidationError
from app.api.v1 import api_v1_bp
from app.services.book_service import book_service
from app.api.v1.schemas.book_schema import book_schema
from app.utils.response import success_response, error_response

@api_v1_bp.route('/books', methods=['POST'])
def create_book():
    try:
        json_data = request.get_json()
        data = book_schema.load(json_data)
        book = book_service.create_book(data)
        result = book_schema.dump(book)
        return success_response(data=result, status_code=201)
    except ValidationError as e:
        return error_response(message="Validasi gagal", errors=e.messages)
```

#### 6. Import Controller
```python
# app/api/v1/__init__.py
# Tambahkan import
from app.api.v1.controllers import book_controller
```

## Mengintegrasikan Real ML Model

### 1. Training & Save Model

```python
# train_model.py
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# Training
X_train = np.array([[20, 85], [15, 70], [30, 95]])  # study_hours, attendance
y_train = np.array([3.2, 2.8, 3.7])  # GPA

model = RandomForestRegressor(n_estimators=100)
model.fit(X_train, y_train)

# Save
joblib.dump(model, 'ml_models/gpa_model.pkl')
print("Model saved!")
```

### 2. Update Prediction Service

```python
# app/ml/prediction_service.py
import joblib
from pathlib import Path

class PredictionService:
    def __init__(self):
        self.model_path = Path(__file__).parent.parent.parent / "ml_models"
        # Load trained model
        try:
            self.model = joblib.load(self.model_path / "gpa_model.pkl")
            self.model_version = "1.0.0-trained"
        except FileNotFoundError:
            self.model = None
            self.model_version = "1.0.0-simple"

    def predict_gpa(self, study_hours: float, attendance_rate: float):
        if self.model:
            # Use trained model
            features = [[study_hours, attendance_rate]]
            predicted_gpa = self.model.predict(features)[0]
        else:
            # Fallback to simple formula
            predicted_gpa = 1.0 + (study_hours/168)*1.5 + (attendance_rate/100)*1.5

        return {
            'predicted_gpa': round(float(predicted_gpa), 2),
            'model_version': self.model_version
        }
```

## Integrasi dengan Frontend

### React/Next.js Example

```javascript
// services/api.js
const API_BASE_URL = 'http://localhost:5000/api';

export const studentAPI = {
  getAllStudents: async () => {
    const response = await fetch(`${API_BASE_URL}/students`);
    return response.json();
  },

  createStudent: async (data) => {
    const response = await fetch(`${API_BASE_URL}/students`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    });
    return response.json();
  },

  predictGPA: async (data) => {
    const response = await fetch(`${API_BASE_URL}/predict/gpa`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    });
    return response.json();
  }
};

// Usage in React component
import { studentAPI } from './services/api';

function StudentForm() {
  const handleSubmit = async (formData) => {
    try {
      const result = await studentAPI.createStudent(formData);
      if (result.success) {
        console.log('Student created:', result.data);
      }
    } catch (error) {
      console.error('Error:', error);
    }
  };
}
```

## Tips & Best Practices

### 1. Layer Separation
- **JANGAN** tulis business logic di controller
- **JANGAN** tulis SQL/queries di service layer
- **GUNAKAN** repository pattern untuk data access

### 2. Error Handling
```python
# Service layer
try:
    result = self.repository.create(data)
except Exception as e:
    raise ServiceException(f"Failed to create: {str(e)}")

# Controller layer
try:
    result = service.create(data)
except ServiceException as e:
    return error_response(message=str(e), status_code=500)
```

### 3. Validation
- Input validation: Di **Schema layer** (Marshmallow)
- Business validation: Di **Service layer**
- Database constraints: Di **Repository/Model layer**

### 4. Testing
```python
# Test service (business logic)
def test_create_student():
    mock_repo = MockStudentRepository()
    service = StudentService(repository=mock_repo)

    data = {"name": "Test", "email": "test@test.com", ...}
    result = service.create_student(data)

    assert result.id is not None
    assert result.name == "Test"
```

### 5. Environment Variables
- Development: Gunakan `.env` file
- Production: Set via environment variables
- **JANGAN COMMIT** file `.env` ke git

## Deploy ke Production

### 1. Gunicorn (Linux/Mac)
```bash
# Install
pip install gunicorn

# Run
gunicorn -w 4 -b 0.0.0.0:5000 "app:create_app()"
```

### 2. Waitress (Windows)
```bash
# Install
pip install waitress

# Run
waitress-serve --port=5000 --call app:create_app
```

### 3. Docker
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:create_app()"]
```

## Troubleshooting

### ImportError
```bash
# Pastikan virtual environment aktif
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Re-install dependencies
pip install -r requirements.txt
```

### CORS Error
Edit `config.py`:
```python
CORS_ORIGINS = ['http://localhost:3000', 'https://yourdomain.com']
```

### Port Already in Use
```bash
# Ganti port di main.py
app.run(host='0.0.0.0', port=8000, debug=True)
```

## Author

Created by **Kurnia Cahya Febryanto** ([@kurniacf](https://github.com/kurniacf))

- LinkedIn: [Kurnia Cahya Febryanto](https://www.linkedin.com/in/kurnia-cahya-febryanto/)
- GitHub: [@kurniacf](https://github.com/kurniacf)

## License

MIT License

Copyright (c) 2024 Kurnia Cahya Febryanto

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

---

⭐ **Star this repository if you find it helpful!**
