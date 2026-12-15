# Convenciones del repositorio

Estas convenciones orientan la documentación y los cambios futuros. No implican
renombrar los archivos, carpetas o identificadores existentes.

## Idioma

- La documentación dirigida a las personas usuarias y colaboradoras se escribe
  en español.
- Los nombres de archivos, carpetas e identificadores nuevos se escriben en
  inglés.
- Los docstrings y comentarios se escriben en español. Se conservan sin traducir
  los nombres de modelos, bibliotecas, API, opciones de línea de comandos y
  otros identificadores externos.

## Nombres

- Los nombres de carpetas y archivos nuevos usan minúsculas y `snake_case`, con
  términos en inglés.
- Los módulos y paquetes Python usan `snake_case`.
- Las funciones y variables usan `snake_case`; las clases, `PascalCase`; y las
  constantes, `UPPER_SNAKE_CASE`.
- Los nombres que formen parte de una interfaz o contrato existente —por
  ejemplo, una opción CLI, una clave de configuración o un archivo producido
  por una herramienta externa— se mantienen para no romper compatibilidad ni
  trazabilidad.

## Docstrings y comentarios

- Los docstrings siguen el formato Google. Los nombres de sección del formato,
  como `Args`, `Returns` y `Raises`, se mantienen; sus explicaciones se redactan
  en español.
- Los comentarios se reservan para aclarar decisiones o comportamientos que no
  resulten evidentes al leer el código. No deben repetir lo que ya expresa el
  código.

## Aplicación

Estas reglas se aplican al crear documentación y al introducir nombres nuevos.
Los nombres actuales se pueden auditar y proponer para una fase futura, pero no
se cambian como parte de esta guía. Cualquier cambio posterior debe conservar
el comportamiento, las interfaces y el flujo de trabajo existentes.
