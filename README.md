# Customer Analytics: segmentación, churn y A/B testing

Proyecto de analítica de clientes de punta a punta: **segmentación** (K-Means vs jerárquico),
**análisis de profundización de producto**, **predicción de churn** (Logistic Regression,
Random Forest, XGBoost + SHAP) y **diseño y análisis de un A/B test** de una campaña de retención.

## Datos
Dataset público *Telco Customer Churn* (muestra de IBM, repositorio Apache-2.0), descargado por
HTTP desde `raw.githubusercontent.com` y cacheado en `data/raw/`. No hay scraping de sitios que
lo prohíban ni datos personales reales.
Si no tienes internet, descarga el CSV manualmente a `data/raw/telco_churn.csv`.

## Ejecución
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                              # todo el pipeline
python main.py --steps segmentation churn   # pasos específicos
python main.py --top-pct 0.2 --save-rate 0.10
pytest
```

## Estructura
```
main.py            orquestador
src/data.py        descarga, limpieza, variables derivadas
src/segmentation.py  K-Means (k por silueta), jerárquico (ARI), perfiles
src/deepening.py   churn vs número de servicios (chi², Spearman)
src/churn.py       modelos, CV, umbral óptimo sin fuga, SHAP, riesgo out-of-fold
src/ab_test.py     tamaño de muestra, aleatorización, z-test, IC, potencia, validación A/A
tests/             pruebas unitarias
outputs/           figuras y reportes generados
```

## Resultados (semilla 42)
| Bloque | Hallazgo |
|---|---|
| Dataset | 7.043 clientes, churn global 26,5 % |
| Segmentación | 3 segmentos: contrato mensual y poca antigüedad (**45 % churn**); clientes antiguos con muchos servicios (**13 %**); clientes de bajo cargo y pocos servicios (**11 %**) |
| Modelos | ROC-AUC en CV ≈ 0,84-0,85 en los tres; PR-AUC en test: XGBoost 0,657, RF 0,649, LR 0,632 |
| SHAP | Tipo de contrato, antigüedad, cargo mensual, falta de seguridad en línea y fibra óptica son los mayores impulsores |
| A/B simulado | Reducción de 59,0 % a 51,4 % de churn (IC 95 % de la diferencia: −11,9 a −3,4 pp), p = 0,0004, potencia 94 % |

### Notas de rigor
- El umbral de decisión se elige con predicciones *out-of-fold* del conjunto de entrenamiento, no con el test.
- El riesgo usado en el A/B test es *out-of-fold* para todos los clientes, así que no hay fuga de información.
- **El efecto de la campaña es simulado**: no existe una campaña real en los datos. El módulo demuestra
  el método (tamaño de muestra, aleatorización, prueba de hipótesis, IC, potencia).
- La validación A/A confirma que la tasa de falsos positivos ronda el 5 % (alfa).
- La relación entre n.º de servicios y churn **no es monótona** (sube hasta 3 servicios y luego baja),
  por eso Spearman ≈ 0 mientras que chi² es muy significativo. Conviene reportar la tabla, no solo la correlación.
- Ante diferencias pequeñas entre modelos (AUC casi iguales), la regresión logística es una opción
  razonable por su simplicidad e interpretabilidad.

## Ideas de extensión
Calibración de probabilidades, análisis de uplift (en vez de solo riesgo), costo-beneficio de la campaña,
dashboard en Streamlit, y orquestación con GitHub Actions.
