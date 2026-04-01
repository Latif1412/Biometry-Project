# Biometric System (Python)

Прототип системы биометрической идентификации и аутентификации по лицу в реальном времени.

## Возможности
- Детекция лица с камеры
- Регистрация пользователей
- Распознавание лиц (LBPH)
- Проверка "живости" (liveness detection)
- Принятие решения (ALLOW / DENY)
- Журналирование событий
- SQLite база пользователей

## Стек
- Python
- OpenCV
- NumPy
- SQLite

## Запуск

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m app.main