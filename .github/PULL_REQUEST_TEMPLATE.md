Replace this paragraph with a written description of the pull request.  Include images and files as necessary to help with the documentation.  Descriptions for trivial and minor pull requests should be brief.

Checklist of items for pull request

- [ ] Replaced section above with description of pull request
- [ ] Titled the pull request as a [conventional commit](https://github.com/modflowpy/flopy/blob/develop/CONTRIBUTING.md#commit) header; the title becomes the changelog entry for `feat`, `fix`, `perf`, and `refactor` changes
- [ ] Closed issue #xxxx
- [ ] Referenced issue or pull request #xxxx
- [ ] Added new test or modified an existing test
- [ ] Ran `ruff format` and `ruff check` on new and modified python files
- [ ] Added docstrings to new and modified public functions, classes, and methods
- [ ] Regenerated the MF6 classes in `flopy/mf6/modflow` after changing the code generator or its templates
- [ ] Added or updated an example or tutorial in [.docs/Notebooks](https://github.com/modflowpy/flopy/tree/develop/.docs/Notebooks)
- [ ] Added a deprecation warning, with the version, for deprecated features ([deprecation policy](https://github.com/modflowpy/flopy/blob/develop/DEVELOPER.md#deprecation-policy))
- [ ] Removed checklist items not relevant to this pull request

For additional information see [instructions for contributing](https://github.com/modflowpy/flopy/blob/develop/CONTRIBUTING.md) and [instructions for developing](https://github.com/modflowpy/flopy/blob/develop/DEVELOPER.md).
