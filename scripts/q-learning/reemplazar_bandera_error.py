import pandas as pd

# Leer el archivo CSV
df = pd.read_csv("data/filtrado_dimensiones_minmax.csv")

# Reemplazar -1111 por -1 en todo el DataFrame
df = df.replace(-1111, -1)

# Guardar el resultado (opcional)
df.to_csv("data/filtrado_dimensiones_minmax_reemplazado.csv", index=False)