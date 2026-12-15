# checa a codebase com o mesmo comando do ci. Se não há erros na checagem, o código passara pelo ci no git
# lembre que pra executar isso, é necessário estar no ambiente virtual com o ruff instalado
python -m ruff check --no-cache