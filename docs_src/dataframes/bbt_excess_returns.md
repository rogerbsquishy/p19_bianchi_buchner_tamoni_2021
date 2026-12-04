# Treasury excess returns

Row `t` holds the excess log return from month-end `t` to `t + 12` on an
`n`-year zero-coupon bond, in percent:

$$rx^{(n)}_{t+12} = n\,y^{(n)}_t - (n-1)\,y^{(n-1)}_{t+12} - y^{(1)}_t$$

with continuously compounded Liu-Wu yields. Columns `xr2`, `xr3`, `xr4`,
`xr5`, `xr7`, `xr10`. Built by `src/build_bbt_dataset.py`; checked against the
GSW curve and against this identity by `src/validate_data.py`.
