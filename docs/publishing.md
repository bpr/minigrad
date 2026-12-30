# Publishing minigrad

minigrad is published to [Mojo Forge](https://prefix.dev/channels/mojo-forge)
(`https://forge.mojolang.org`) as a `noarch` conda package of its `.mojo`
sources, built by `pixi-build-mojo` from the `[package]` tables of `pixi.toml`.
The user's Mojo compiles them, so one package serves Mojo 1.3 and 1.4.
It runs on Linux (x86-64 and ARM) and macOS (Apple silicon); versions up to
0.2.1 on Linux x86-64 only, though they install elsewhere. The Python bindings
are not in it.

`LICENSES` is `LICENSE` followed by `NOTICE`, as a package can name only one
license file. Write it again if either changes.

## Upper bounds

`[package.run-dependencies]` has an upper bound on `mojo` and on `molina`,
because a new minor version of either may break this one, and a published
package can't be changed. To raise a bound, run the tests with the new version
first, then release. The job `nightly` of `.github/workflows/test.yml` runs them
every week with the newest Mojo nightly.

## Trying a package

```sh
pixi publish --path . --target-dir /tmp/minigrad-build
```

## Releasing a version

The first time, claim the name at
<https://prefix.dev/channels/mojo-forge/claim> and link it to
`bpr/minigrad` and `publish.yml`.

1. Run `pixi run test`.
2. Set `version` in `pixi.toml`, commit, and push.
3. `git tag v0.1.0 && git push origin v0.1.0`, with that version. The tag
   starts `.github/workflows/publish.yml`, which signs in to prefix.dev as
   that workflow, without a stored key.
4. Add the package to a project in an empty directory, and run a program that
   imports `minigrad` and `minigrad.linalg`.

mojepa takes minigrad from Mojo Forge too: release minigrad before a mojepa
that needs its changes.
