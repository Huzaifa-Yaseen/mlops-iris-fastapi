import sys
import requests

base = (sys.argv[1] if len(sys.argv) > 1 else 'http://127.0.0.1:8000').rstrip('/')
cases = [({'sepal_length':5.1,'sepal_width':3.5,'petal_length':1.4,'petal_width':0.2}, 'setosa'), ({'sepal_length':6.0,'sepal_width':2.9,'petal_length':4.5,'petal_width':1.5}, 'versicolor'), ({'sepal_length':6.5,'sepal_width':3.0,'petal_length':5.8,'petal_width':2.2}, 'virginica')]
for route in ['/', '/health', '/docs', '/openapi.json']:
    response = requests.get(base + route, timeout=120)
    print(f'GET {route}: {response.status_code}')
    assert response.status_code == 200
for payload, expected in cases:
    response = requests.post(base + '/predict', json=payload, timeout=120)
    print(f'POST /predict: {response.status_code} {response.json()}')
    assert response.status_code == 200 and response.json()['prediction'] == expected
response = requests.post(base + '/predict', json={**cases[0][0], 'petal_length': -1}, timeout=120)
print(f'Invalid input: {response.status_code}')
assert response.status_code == 422
print('All 8 checks passed.')
