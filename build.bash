source VERSION

# Detecta branch atual e adiciona -beta se não for main/master
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
if [[ "$CURRENT_BRANCH" != "main" && "$CURRENT_BRANCH" != "master" ]]; then
  VERSION="${VERSION}-b.0"
fi

sed -e 's#{VERSION}#'"${VERSION}"'#g' pyproject_template.toml > pyproject.toml

poetry build

git add --all
git commit -m "Building a new version ${VERSION}"
git tag -a ${VERSION} -m "Building a new version ${VERSION}"
git push
git push origin ${VERSION}